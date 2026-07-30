from __future__ import annotations

import json
from pathlib import Path

import av
import h5py
import numpy as np
import pytest

from lerobot_teleopit.data.converter import convert_dataset
from lerobot_teleopit.data.source_schema import IMAGE_KEY


def _write_video(
    path: Path,
    frames: int,
    *,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for index in range(frames):
            image = np.full((height, width, 3), (index * 40) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_source(root: Path, frames: int = 2) -> None:
    schema = {
        "format": "teleopit_hdf5",
        "version": 4,
        "fps": 30,
        "robot_type": "unitree_g1_29dof",
        "hand_type": "linkerhand_o6",
        "neck_type": "openneck",
        "features": {
            "frame_index": {"dtype": "int64", "shape": []},
            "timestamp": {"dtype": "float64", "shape": [], "units": "seconds"},
            "observation.state": {
                "dtype": "float32",
                "shape": [68],
                "names": [f"state_{index}" for index in range(68)],
                "groups": {
                    "joint_pos": [0, 29],
                    "joint_vel": [29, 58],
                    "base_quat_wxyz": [58, 62],
                    "base_ang_vel": [62, 65],
                    "projected_gravity": [65, 68],
                },
            },
            "observation.state.hand": {
                "dtype": "float32",
                "shape": [12],
                "names": [f"hand_{index}" for index in range(12)],
                "groups": {
                    "left_hand_state": [0, 6],
                    "right_hand_state": [6, 12],
                },
            },
            "observation.state.neck": {
                "dtype": "float32",
                "shape": [2],
                "names": ["yaw_deg", "pitch_deg"],
                "units": "degrees",
            },
            "observation.mode": {"dtype": "int8", "shape": []},
            "action": {
                "dtype": "float32",
                "shape": [36],
                "names": [f"action_{index}" for index in range(36)],
                "groups": {
                    "root_pos": [0, 3],
                    "root_quat_wxyz": [3, 7],
                    "reference_joint_pos": [7, 36],
                },
            },
            "action.hand": {
                "dtype": "float32",
                "shape": [12],
                "names": [f"hand_{index}" for index in range(12)],
            },
            "action.neck": {
                "dtype": "float32",
                "shape": [2],
                "names": ["yaw_deg", "pitch_deg"],
                "units": "degrees",
            },
            IMAGE_KEY: {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channel"],
            },
        },
    }
    root.mkdir()
    (root / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    data_path = root / "data" / "episode_000000.h5"
    data_path.parent.mkdir()
    body = np.zeros((frames, 36), dtype=np.float32)
    body[:, 2] = 0.78
    body[:, 3] = 1.0
    state = np.zeros((frames, 68), dtype=np.float32)
    state[:, 58] = 1.0
    state[:, 67] = -1.0
    hand_state = np.full((frames, 12), 250.0, dtype=np.float32)
    neck_state = np.tile(np.array([5.0, 10.0], dtype=np.float32), (frames, 1))
    hand = np.full((frames, 12), 250.0, dtype=np.float32)
    neck = np.zeros((frames, 2), dtype=np.float32)
    with h5py.File(data_path, "w") as handle:
        handle.create_dataset("frame_index", data=np.arange(frames, dtype=np.int64))
        handle.create_dataset("timestamp", data=np.arange(frames, dtype=np.float64) / 30.0)
        handle.create_dataset("observation.state", data=state)
        handle.create_dataset("observation.state.hand", data=hand_state)
        handle.create_dataset("observation.state.neck", data=neck_state)
        handle.create_dataset("observation.mode", data=np.ones(frames, dtype=np.int8))
        handle.create_dataset("action", data=body)
        handle.create_dataset("action.hand", data=hand)
        handle.create_dataset("action.neck", data=neck)
    video_path = root / "videos" / "d435i_rgb" / "episode_000000.mp4"
    _write_video(video_path, frames)
    manifest = {
        "episode_index": 0,
        "frames": frames,
        "task": "smoke",
        "data": "data/episode_000000.h5",
        "videos": {IMAGE_KEY: "videos/d435i_rgb/episode_000000.mp4"},
    }
    (root / "episodes.jsonl").write_text(json.dumps(manifest) + "\n", encoding="utf-8")


def test_direct_v4_conversion_and_reload(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    _write_source(source)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf-cache"))

    report = convert_dataset(
        source_root=source,
        output_root=output,
        repo_id="local/converter-test",
    )

    assert report["episodes"] == 1
    assert report["frames"] == 2
    assert report["video_encoder"]["vcodec"] == "h264"
    assert set(report) == {
        "format",
        "repo_id",
        "source_root",
        "output_root",
        "source_schema_sha256",
        "source_manifest_sha256",
        "source_format",
        "source_version",
        "fps",
        "episodes",
        "frames",
        "episode_reports",
        "video_encoder",
        "versions",
    }

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        repo_id="local/converter-test",
        root=output,
        video_backend="pyav",
        return_uint8=True,
    )
    assert len(dataset) == 2
    assert dataset.num_episodes == 1
    assert tuple(dataset[0][IMAGE_KEY].shape) == (3, 480, 640)
    assert tuple(dataset[0]["observation.state"].shape) == (43,)
    np.testing.assert_allclose(dataset[0]["observation.state"][29:41], 0.0)
    np.testing.assert_allclose(dataset[0]["observation.state"][41:43], [5.0, 10.0])


def test_conversion_rejects_video_frame_count_mismatch(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    _write_source(source, frames=2)
    _write_video(source / "videos" / "d435i_rgb" / "episode_000000.mp4", frames=1)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf-cache"))

    with pytest.raises(ValueError, match="has 1 decoded frames, expected 2"):
        convert_dataset(
            source_root=source,
            output_root=output,
            repo_id="local/frame-count-mismatch",
        )


def test_conversion_rejects_video_shape_mismatch(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    _write_source(source, frames=2)
    _write_video(
        source / "videos" / "d435i_rgb" / "episode_000000.mp4",
        frames=2,
        width=320,
        height=240,
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf-cache"))

    with pytest.raises(ValueError, match="frame shape must be"):
        convert_dataset(
            source_root=source,
            output_root=output,
            repo_id="local/shape-mismatch",
        )
