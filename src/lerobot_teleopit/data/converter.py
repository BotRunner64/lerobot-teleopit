"""Direct Teleopit HDF5/MP4 to LeRobot Dataset v3 conversion."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from lerobot_teleopit.data.action_codec import (
    EpisodeAnchor,
    build_policy_states,
    decode_canonical_actions,
    encode_canonical_actions,
    localize_reference_actions,
    quaternion_angular_error,
)
from lerobot_teleopit.data.source_schema import (
    HAND_STATE_KEY,
    IMAGE_KEY,
    NECK_STATE_KEY,
    SourceDataset,
    SourceEpisode,
)
from lerobot_teleopit.hand_calibration import HandCalibration

LOGGER = logging.getLogger(__name__)
REPORT_FILENAME = "teleopit_conversion.json"
ROUND_TRIP_FLOAT_ATOL = 2e-5
ROUND_TRIP_QUATERNION_RAD_ATOL = 1e-5


@dataclass(frozen=True)
class PreparedEpisode:
    source: SourceEpisode
    policy_state: np.ndarray
    canonical_action: np.ndarray
    anchor: EpisodeAnchor
    mode_counts: dict[str, int]


def convert_dataset(
    *,
    source_root: str | Path,
    output_root: str | Path,
    repo_id: str,
    force: bool = False,
    workers: int = 4,
) -> dict[str, Any]:
    if not repo_id or "/" not in repo_id:
        raise ValueError("repo_id must have the stable form '<owner>/<dataset>'")
    if workers < 1:
        raise ValueError("workers must be positive")
    hand_calibration = HandCalibration.load()
    source = SourceDataset.load(source_root)
    output = Path(output_root).expanduser().resolve()
    _prepare_output(source.root, output, force=force)

    LOGGER.info(
        "Preparing %d episodes and %d frames with %d worker(s)",
        len(source.episodes),
        source.total_frames,
        workers,
    )
    prepare = partial(
        _prepare_episode,
        fps=source.fps,
        hand_calibration=hand_calibration,
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        prepared = list(executor.map(prepare, source.episodes))

    LeRobotDataset, RGBEncoderConfig, VideoEncodingManager = _lerobot_types()
    features = _lerobot_features(source.schema)
    rgb_encoder = RGBEncoderConfig(vcodec="h264", crf=23, preset="fast", g=2)
    LOGGER.info("Encoding video with LeRobot streaming writer (%s)", rgb_encoder.vcodec)
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output,
        fps=source.fps,
        features=features,
        robot_type="unitree_g1_29dof",
        use_videos=True,
        video_backend="pyav",
        rgb_encoder=rgb_encoder,
        streaming_encoding=True,
    )

    with VideoEncodingManager(dataset):
        for episode in prepared:
            for frame_index, image in enumerate(
                iter_rgb_frames(
                    episode.source.video_path,
                    expected_frames=episode.source.frames,
                    fps=source.fps,
                    image_shape=(480, 640, 3),
                    decoder_threads=workers,
                )
            ):
                dataset.add_frame(
                    {
                        IMAGE_KEY: image,
                        "observation.state": episode.policy_state[frame_index],
                        "action": episode.canonical_action[frame_index],
                        "task": episode.source.task,
                    }
                )
            dataset.save_episode()
            LOGGER.info(
                "Wrote LeRobot episode %06d (%d frames)",
                episode.source.index,
                episode.source.frames,
            )

    report = _conversion_report(
        source=source,
        output=output,
        repo_id=repo_id,
        prepared=prepared,
    )
    (output / REPORT_FILENAME).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def _prepare_output(source: Path, output: Path, *, force: bool) -> None:
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError(
            "output_root must be separate from, and must not contain, the source dataset"
        )
    if output.exists():
        if output.is_symlink():
            raise ValueError(f"Refusing a symlink output_root: {output}")
        has_content = output.is_file() or any(output.iterdir())
        if has_content and not force:
            raise ValueError(f"Output is not empty: {output}; pass --force to replace it")
        if output.is_file():
            if not force:
                raise ValueError(f"Output is a file: {output}; pass --force to replace it")
            output.unlink()
        else:
            shutil.rmtree(output)


def _prepare_episode(
    episode: SourceEpisode,
    *,
    fps: int,
    hand_calibration: HandCalibration,
) -> PreparedEpisode:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "Conversion requires h5py; install with `uv sync --extra dataset`"
        ) from exc
    expected = {
        "frame_index": (np.dtype("int64"), (episode.frames,)),
        "timestamp": (np.dtype("float64"), (episode.frames,)),
        "observation.state": (np.dtype("float32"), (episode.frames, 68)),
        HAND_STATE_KEY: (np.dtype("float32"), (episode.frames, 12)),
        NECK_STATE_KEY: (np.dtype("float32"), (episode.frames, 2)),
        "observation.mode": (np.dtype("int8"), (episode.frames,)),
        "action": (np.dtype("float32"), (episode.frames, 36)),
        "action.hand": (np.dtype("float32"), (episode.frames, 12)),
        "action.neck": (np.dtype("float32"), (episode.frames, 2)),
    }
    arrays: dict[str, np.ndarray] = {}
    with h5py.File(episode.data_path, "r") as handle:
        if set(handle.keys()) != set(expected):
            raise ValueError(
                f"HDF5 feature mismatch in {episode.data_path}: "
                f"expected={sorted(expected)}, got={sorted(handle.keys())}"
            )
        for name, (expected_dtype, expected_shape) in expected.items():
            dataset = handle[name]
            if dataset.dtype != expected_dtype or dataset.shape != expected_shape:
                raise ValueError(
                    f"{episode.data_path}:{name} expected dtype={expected_dtype}, "
                    f"shape={expected_shape}; got dtype={dataset.dtype}, shape={dataset.shape}"
                )
            arrays[name] = dataset[...]

    frame_index = arrays["frame_index"]
    if not np.array_equal(frame_index, np.arange(episode.frames, dtype=np.int64)):
        raise ValueError(f"{episode.data_path}:frame_index must be contiguous from zero")
    expected_timestamps = np.arange(episode.frames, dtype=np.float64) / float(fps)
    if not np.allclose(arrays["timestamp"], expected_timestamps, rtol=0.0, atol=1e-9):
        raise ValueError(f"{episode.data_path}:timestamp must equal frame_index / {fps}")
    for name, array in arrays.items():
        if np.issubdtype(array.dtype, np.floating) and not np.all(np.isfinite(array)):
            raise ValueError(f"{episode.data_path}:{name} contains non-finite values")
    modes, counts = np.unique(arrays["observation.mode"], return_counts=True)
    if not set(map(int, modes)).issubset({0, 1, 2, 3}):
        raise ValueError(f"{episode.data_path}:observation.mode contains an unknown code")
    mode_counts = {str(int(mode)): int(count) for mode, count in zip(modes, counts, strict=True)}

    _validate_source_quaternion_norms(arrays["action"][:, 3:7], "action", episode)
    local_body, anchor = localize_reference_actions(arrays["action"])
    policy_state = build_policy_states(
        arrays["observation.state"],
        arrays[HAND_STATE_KEY],
        arrays[NECK_STATE_KEY],
        hand_calibration,
    )
    canonical = encode_canonical_actions(
        local_body,
        arrays["action.hand"],
        arrays["action.neck"],
        hand_calibration,
    )
    _validate_round_trip(
        canonical=canonical,
        anchor=anchor,
        hand_calibration=hand_calibration,
        source_body=arrays["action"],
        source_hand=arrays["action.hand"],
        source_neck=arrays["action.neck"],
        episode=episode,
    )
    return PreparedEpisode(
        source=episode,
        policy_state=policy_state,
        canonical_action=canonical,
        anchor=anchor,
        mode_counts=mode_counts,
    )


def _validate_source_quaternion_norms(
    quaternions: np.ndarray, name: str, episode: SourceEpisode
) -> None:
    norms = np.linalg.norm(quaternions.astype(np.float64), axis=1)
    invalid = np.flatnonzero(~np.isfinite(norms) | (np.abs(norms - 1.0) > 1e-3))
    if len(invalid):
        index = int(invalid[0])
        raise ValueError(
            f"{episode.data_path}:{name} quaternion at frame {index} has norm {norms[index]:.6g}"
        )


def _validate_round_trip(
    *,
    canonical: np.ndarray,
    anchor: EpisodeAnchor,
    hand_calibration: HandCalibration,
    source_body: np.ndarray,
    source_hand: np.ndarray,
    source_neck: np.ndarray,
    episode: SourceEpisode,
) -> None:
    body, hand, neck = decode_canonical_actions(canonical, anchor, hand_calibration)
    body_columns = np.r_[0:3, 7:36]
    if not np.allclose(
        body[:, body_columns],
        source_body[:, body_columns],
        rtol=0.0,
        atol=ROUND_TRIP_FLOAT_ATOL,
    ):
        raise ValueError(f"Episode {episode.index} body action failed canonical round-trip")
    maximum_angle = float(np.max(quaternion_angular_error(body[:, 3:7], source_body[:, 3:7])))
    if maximum_angle > ROUND_TRIP_QUATERNION_RAD_ATOL:
        raise ValueError(
            f"Episode {episode.index} quaternion round-trip error {maximum_angle:.6g} rad"
        )
    if not np.allclose(hand, source_hand, rtol=0.0, atol=ROUND_TRIP_FLOAT_ATOL):
        raise ValueError(f"Episode {episode.index} hand action failed canonical round-trip")
    if not np.allclose(neck, source_neck, rtol=0.0, atol=ROUND_TRIP_FLOAT_ATOL):
        raise ValueError(f"Episode {episode.index} neck action failed canonical round-trip")


def iter_rgb_frames(
    path: Path,
    *,
    expected_frames: int,
    fps: int,
    image_shape: tuple[int, int, int],
    decoder_threads: int = 1,
) -> Iterator[np.ndarray]:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "Conversion requires PyAV; install with `uv sync --extra dataset`"
        ) from exc
    with av.open(str(path), mode="r") as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError(f"{path} must contain exactly one video stream, got {len(streams)}")
        stream = streams[0]
        if (stream.height, stream.width, 3) != image_shape:
            raise ValueError(
                f"{path} frame shape must be {image_shape}, got {(stream.height, stream.width, 3)}"
            )
        if stream.average_rate is None or Fraction(stream.average_rate) != Fraction(fps, 1):
            raise ValueError(f"{path} average frame rate must be {fps}, got {stream.average_rate}")
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = decoder_threads
        count = 0
        for frame in container.decode(stream):
            if count >= expected_frames:
                raise ValueError(f"{path} has more than the expected {expected_frames} frames")
            image = frame.to_ndarray(format="rgb24")
            if image.dtype != np.uint8 or image.shape != image_shape:
                raise ValueError(
                    f"{path} decoded frame {count} has dtype={image.dtype}, shape={image.shape}"
                )
            count += 1
            yield np.ascontiguousarray(image)
        if count != expected_frames:
            raise ValueError(f"{path} has {count} decoded frames, expected {expected_frames}")


def _lerobot_types() -> tuple[type[Any], type[Any], type[Any]]:
    try:
        from lerobot.configs import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets.video_utils import VideoEncodingManager
    except ImportError as exc:
        raise RuntimeError(
            "Conversion requires LeRobot dataset dependencies; "
            "install with `uv sync --extra dataset`"
        ) from exc
    return LeRobotDataset, RGBEncoderConfig, VideoEncodingManager


def _lerobot_features(schema: dict[str, Any]) -> dict[str, dict[str, object]]:
    body_state_names = list(schema["features"]["observation.state"]["names"])[:29]
    hand_state_names = [
        f"{name}.closure" for name in schema["features"][HAND_STATE_KEY]["names"]
    ]
    neck_state_names = [
        f"neck.{name}" for name in schema["features"][NECK_STATE_KEY]["names"]
    ]
    state_names = body_state_names + hand_state_names + neck_state_names
    body_names = list(schema["features"]["action"]["names"])
    body_names[:7] = [
        "root_pos.local_x",
        "root_pos.local_y",
        "root_pos.absolute_z",
        "root_quat.local_w",
        "root_quat.local_x",
        "root_quat.local_y",
        "root_quat.local_z",
    ]
    hand_names = [f"{name}.closure" for name in schema["features"]["action.hand"]["names"]]
    action_names = body_names + hand_names + ["neck.yaw_deg", "neck.pitch_deg"]
    if len(state_names) != 43 or len(action_names) != 50:
        raise ValueError("Source feature names do not match the canonical dimensions")
    return {
        IMAGE_KEY: {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (43,),
            "names": state_names,
        },
        "action": {"dtype": "float32", "shape": (50,), "names": action_names},
    }


def _conversion_report(
    *,
    source: SourceDataset,
    output: Path,
    repo_id: str,
    prepared: list[PreparedEpisode],
) -> dict[str, Any]:
    return {
        "format": "lerobot-teleopit-conversion-report",
        "repo_id": repo_id,
        "source_root": str(source.root),
        "output_root": str(output),
        "source_schema_sha256": _file_sha256(source.schema_path),
        "source_manifest_sha256": _file_sha256(source.manifest_path),
        "source_format": source.schema["format"],
        "source_version": source.schema["version"],
        "fps": source.fps,
        "episodes": len(prepared),
        "frames": source.total_frames,
        "episode_reports": [
            {
                "episode_index": item.source.index,
                "frames": item.source.frames,
                "task": item.source.task,
                "data": str(item.source.data_path.relative_to(source.root)),
                "video": str(item.source.video_path.relative_to(source.root)),
                "anchor": item.anchor.to_dict(),
                "mode_counts": item.mode_counts,
            }
            for item in prepared
        ],
        "video_encoder": {
            "vcodec": "h264",
            "pixel_format": "yuv420p",
            "crf": 23,
            "gop": 2,
        },
        "versions": {
            "lerobot_teleopit": _package_version("lerobot-teleopit"),
            "lerobot": _package_version("lerobot"),
            "repository_commit": _repository_commit(),
            "repository_dirty": _repository_dirty(),
        },
    }


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _repository_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[3],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _repository_dirty() -> bool | str:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=Path(__file__).resolve().parents[3],
        check=False,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else "unknown"
