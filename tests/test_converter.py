from __future__ import annotations

import json
from pathlib import Path

import av
import h5py
import numpy as np

from lerobot_teleopit.data.converter import convert_dataset
from lerobot_teleopit.data.source_schema import IMAGE_KEY
from lerobot_teleopit.data.validation import validate_dataset


def _write_video(path: Path, frames: int) -> None:
    path.parent.mkdir(parents=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = 640
        stream.height = 480
        stream.pix_fmt = "yuv420p"
        for index in range(frames):
            image = np.full((480, 640, 3), index * 40, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _write_source(root: Path, frames: int = 2) -> None:
    schema = {
        "format": "teleopit_hdf5",
        "version": 3,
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
    hand = np.full((frames, 12), 250.0, dtype=np.float32)
    neck = np.zeros((frames, 2), dtype=np.float32)
    with h5py.File(data_path, "w") as handle:
        handle.create_dataset("frame_index", data=np.arange(frames, dtype=np.int64))
        handle.create_dataset("timestamp", data=np.arange(frames, dtype=np.float64) / 30.0)
        handle.create_dataset("observation.state", data=state)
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


def test_direct_v3_conversion_and_reload(tmp_path: Path, monkeypatch) -> None:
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
    assert report["validation"]["status"] == "passed"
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
        "validation",
    }
    assert validate_dataset(root=output, repo_id="local/converter-test") == {
        "status": "passed",
        "episodes": 1,
        "frames": 2,
        "fps": 30,
    }
