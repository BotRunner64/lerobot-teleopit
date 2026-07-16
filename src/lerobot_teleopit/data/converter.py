"""Direct Teleopit HDF5/MP4 to LeRobot Dataset v3 conversion."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from lerobot_teleopit.contracts import ConversionSpec, ProtocolSpec
from lerobot_teleopit.data.action_codec import (
    EpisodeAnchor,
    decode_canonical_actions,
    encode_canonical_actions,
    localize_episode,
    quaternion_angular_error,
)
from lerobot_teleopit.data.source_schema import IMAGE_KEY, SourceDataset, SourceEpisode

LOGGER = logging.getLogger(__name__)
REPORT_FILENAME = "teleopit_conversion.json"
ROUND_TRIP_FLOAT_ATOL = 2e-5
ROUND_TRIP_QUATERNION_RAD_ATOL = 1e-5


@dataclass(frozen=True)
class PreparedEpisode:
    source: SourceEpisode
    source_body: np.ndarray
    source_hand: np.ndarray
    source_neck: np.ndarray
    localized_state: np.ndarray
    canonical_action: np.ndarray
    anchor: EpisodeAnchor
    mode_counts: dict[str, int]


def convert_dataset(
    *,
    source_root: str | Path,
    output_root: str | Path,
    repo_id: str,
    force: bool = False,
    conversion_spec_path: str | Path | None = None,
    protocol_spec_path: str | Path | None = None,
) -> dict[str, Any]:
    if not repo_id or "/" not in repo_id:
        raise ValueError("repo_id must have the stable form '<owner>/<dataset>'")
    conversion_spec = ConversionSpec.load(conversion_spec_path)
    protocol_spec = ProtocolSpec.load(protocol_spec_path)
    source = SourceDataset.load(source_root, conversion_spec)
    output = Path(output_root).expanduser().resolve()
    _prepare_output(source.root, output, force=force)

    LOGGER.info(
        "Preflighting %d episodes and %d frames before creating output",
        len(source.episodes),
        source.total_frames,
    )
    prepared = [
        _prepare_episode(episode, fps=source.fps, conversion_spec=conversion_spec)
        for episode in source.episodes
    ]
    for episode in prepared:
        decoded_frames = sum(
            1
            for _ in iter_rgb_frames(
                episode.source.video_path,
                expected_frames=episode.source.frames,
                fps=source.fps,
                image_shape=(480, 640, 3),
            )
        )
        if decoded_frames != episode.source.frames:
            raise AssertionError("iter_rgb_frames returned an unexpected frame count")
        LOGGER.info(
            "Preflight episode %06d: %d HDF5 rows and RGB frames",
            episode.source.index,
            episode.source.frames,
        )

    LeRobotDataset, RGBEncoderConfig = _lerobot_types()
    features = _lerobot_features(source.schema)
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=output,
        fps=source.fps,
        features=features,
        robot_type="unitree_g1_29dof",
        use_videos=True,
        video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=23, preset="fast", g=2),
    )
    for episode in prepared:
        for frame_index, image in enumerate(
            iter_rgb_frames(
                episode.source.video_path,
                expected_frames=episode.source.frames,
                fps=source.fps,
                image_shape=(480, 640, 3),
            )
        ):
            dataset.add_frame(
                {
                    IMAGE_KEY: image,
                    "observation.state": episode.localized_state[frame_index],
                    "action": episode.canonical_action[frame_index],
                    "task": episode.source.task,
                }
            )
        dataset.save_episode(parallel_encoding=False)
        LOGGER.info(
            "Wrote LeRobot episode %06d (%d frames)",
            episode.source.index,
            episode.source.frames,
        )
    dataset.finalize()

    validation = validate_generated_dataset(
        output_root=output,
        repo_id=repo_id,
        prepared=prepared,
        expected_fps=source.fps,
    )
    report = _conversion_report(
        source=source,
        output=output,
        repo_id=repo_id,
        conversion_spec=conversion_spec,
        protocol_spec=protocol_spec,
        prepared=prepared,
        validation=validation,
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
    conversion_spec: ConversionSpec,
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
    _validate_source_quaternion_norms(
        arrays["observation.state"][:, 58:62], "observation.state", episode
    )
    local_body, local_state, anchor = localize_episode(
        arrays["action"], arrays["observation.state"]
    )
    canonical = encode_canonical_actions(
        local_body,
        arrays["action.hand"],
        arrays["action.neck"],
        conversion_spec,
    )
    _validate_round_trip(
        canonical=canonical,
        anchor=anchor,
        conversion_spec=conversion_spec,
        source_body=arrays["action"],
        source_hand=arrays["action.hand"],
        source_neck=arrays["action.neck"],
        episode=episode,
    )
    return PreparedEpisode(
        source=episode,
        source_body=arrays["action"],
        source_hand=arrays["action.hand"],
        source_neck=arrays["action.neck"],
        localized_state=local_state,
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
    conversion_spec: ConversionSpec,
    source_body: np.ndarray,
    source_hand: np.ndarray,
    source_neck: np.ndarray,
    episode: SourceEpisode,
) -> None:
    body, hand, neck = decode_canonical_actions(canonical, anchor, conversion_spec)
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


def _lerobot_types() -> tuple[type[Any], type[Any]]:
    try:
        from lerobot.configs import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "Conversion requires LeRobot dataset dependencies; "
            "install with `uv sync --extra dataset`"
        ) from exc
    return LeRobotDataset, RGBEncoderConfig


def _lerobot_features(schema: dict[str, Any]) -> dict[str, dict[str, object]]:
    state_names = list(schema["features"]["observation.state"]["names"])
    state_names[58:62] = [
        "base_quat.local_w",
        "base_quat.local_x",
        "base_quat.local_y",
        "base_quat.local_z",
    ]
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
    if len(state_names) != 68 or len(action_names) != 50:
        raise ValueError("Source feature names do not match the canonical dimensions")
    return {
        IMAGE_KEY: {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (68,),
            "names": state_names,
        },
        "action": {"dtype": "float32", "shape": (50,), "names": action_names},
    }


def validate_generated_dataset(
    *,
    output_root: Path,
    repo_id: str,
    prepared: list[PreparedEpisode],
    expected_fps: int,
) -> dict[str, object]:
    LeRobotDataset, _ = _lerobot_types()
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=output_root,
        video_backend="pyav",
        return_uint8=True,
    )
    expected_frames = sum(item.source.frames for item in prepared)
    if len(dataset) != expected_frames:
        raise ValueError(f"Reloaded LeRobot frame count {len(dataset)} != {expected_frames}")
    if dataset.num_episodes != len(prepared):
        raise ValueError(
            f"Reloaded LeRobot episode count {dataset.num_episodes} != {len(prepared)}"
        )
    if int(dataset.fps) != expected_fps:
        raise ValueError(f"Reloaded LeRobot fps {dataset.fps} != {expected_fps}")

    expected_actions = np.concatenate([item.canonical_action for item in prepared])
    expected_states = np.concatenate([item.localized_state for item in prepared])
    frame_offset = 0
    for episode in prepared:
        for _local_index in range(episode.source.frames):
            item = dataset[frame_offset]
            action = _to_numpy(item["action"])
            state = _to_numpy(item["observation.state"])
            image = item[IMAGE_KEY]
            image_shape = tuple(int(value) for value in image.shape)
            if action.shape != (50,) or state.shape != (68,) or image_shape != (3, 480, 640):
                raise ValueError(
                    f"Reloaded frame {frame_offset} has action={action.shape}, "
                    f"state={state.shape}, image={image_shape}"
                )
            if item["task"] != episode.source.task:
                raise ValueError(
                    f"Reloaded frame {frame_offset} task {item['task']!r} "
                    f"!= {episode.source.task!r}"
                )
            if not np.all(np.isfinite(action)) or not np.all(np.isfinite(state)):
                raise ValueError(f"Reloaded frame {frame_offset} contains non-finite values")
            if not np.array_equal(action, expected_actions[frame_offset]):
                raise ValueError(f"Reloaded action differs at frame {frame_offset}")
            if not np.array_equal(state, expected_states[frame_offset]):
                raise ValueError(f"Reloaded state differs at frame {frame_offset}")
            frame_offset += 1
        LOGGER.info("Reloaded and validated episode %06d", episode.source.index)
    return {
        "status": "passed",
        "episodes_iterated": len(prepared),
        "frames_iterated": frame_offset,
        "full_action_round_trip": True,
        "all_images_decoded": True,
    }


def _to_numpy(value: object) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach().cpu().numpy()
    return np.asarray(value)


def _conversion_report(
    *,
    source: SourceDataset,
    output: Path,
    repo_id: str,
    conversion_spec: ConversionSpec,
    protocol_spec: ProtocolSpec,
    prepared: list[PreparedEpisode],
    validation: dict[str, object],
) -> dict[str, Any]:
    return {
        "format": "lerobot-teleopit-conversion-report",
        "version": 1,
        "repo_id": repo_id,
        "source_root": str(source.root),
        "output_root": str(output),
        "source_schema_sha256": _file_sha256(source.schema_path),
        "source_manifest_sha256": _file_sha256(source.manifest_path),
        "conversion_spec_sha256": conversion_spec.sha256,
        "protocol_sha256": protocol_spec.sha256,
        "protocol_version": protocol_spec.version,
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
        "video_encoder": {"codec": "h264", "pixel_format": "yuv420p", "crf": 23},
        "versions": {
            "lerobot_teleopit": _package_version("lerobot-teleopit"),
            "lerobot": _package_version("lerobot"),
            "repository_commit": _repository_commit(),
            "repository_dirty": _repository_dirty(),
        },
        "validation": validation,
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--conversion-spec", type=Path)
    parser.add_argument("--protocol-spec", type=Path)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    report = convert_dataset(
        source_root=args.source,
        output_root=args.output,
        repo_id=args.repo_id,
        force=args.force,
        conversion_spec_path=args.conversion_spec,
        protocol_spec_path=args.protocol_spec,
    )
    print(
        f"Converted {report['episodes']} episodes / {report['frames']} frames "
        f"to {report['output_root']}"
    )


if __name__ == "__main__":
    main()
