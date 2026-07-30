from __future__ import annotations

import json
from pathlib import Path

import pytest

from lerobot_teleopit.data.source_schema import IMAGE_KEY, SourceDataset


def _source_schema() -> dict[str, object]:
    return {
        "format": "teleopit_hdf5",
        "version": 4,
        "fps": 30,
        "robot_type": "unitree_g1_29dof",
        "hand_type": "linkerhand_o6",
        "neck_type": "openneck",
        "features": {
            "frame_index": {"dtype": "int64", "shape": []},
            "timestamp": {"dtype": "float64", "shape": []},
            "observation.state": {
                "dtype": "float32",
                "shape": [68],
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
                "groups": {
                    "root_pos": [0, 3],
                    "root_quat_wxyz": [3, 7],
                    "reference_joint_pos": [7, 36],
                },
            },
            "action.hand": {"dtype": "float32", "shape": [12]},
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


def _write_source(root: Path) -> None:
    (root / "data").mkdir(parents=True)
    (root / "videos" / "d435i_rgb").mkdir(parents=True)
    (root / "schema.json").write_text(json.dumps(_source_schema()), encoding="utf-8")
    (root / "data" / "episode_000000.h5").touch()
    (root / "videos" / "d435i_rgb" / "episode_000000.mp4").touch()
    entry = {
        "episode_index": 0,
        "frames": 3,
        "task": "pick up cup",
        "data": "data/episode_000000.h5",
        "videos": {IMAGE_KEY: "videos/d435i_rgb/episode_000000.mp4"},
    }
    (root / "episodes.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")


def test_loads_strict_committed_source(tmp_path: Path) -> None:
    _write_source(tmp_path)
    source = SourceDataset.load(tmp_path)
    assert source.total_frames == 3
    assert source.episodes[0].task == "pick up cup"


def test_rejects_missing_required_feature(tmp_path: Path) -> None:
    _write_source(tmp_path)
    schema = _source_schema()
    del schema["features"]["action.hand"]  # type: ignore[index]
    (tmp_path / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(ValueError, match="feature set mismatch"):
        SourceDataset.load(tmp_path)


def test_rejects_invalid_dex_state_layout(tmp_path: Path) -> None:
    _write_source(tmp_path)
    schema = _source_schema()
    schema["features"]["observation.state.hand"]["groups"] = {  # type: ignore[index]
        "left_hand_state": [0, 12]
    }
    (tmp_path / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(ValueError, match="hand-state groups"):
        SourceDataset.load(tmp_path)


def test_rejects_uncommitted_episode_file(tmp_path: Path) -> None:
    _write_source(tmp_path)
    (tmp_path / "data" / "episode_000001.h5").touch()
    with pytest.raises(ValueError, match="do not match episodes.jsonl"):
        SourceDataset.load(tmp_path)
