from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from lerobot_teleopit.data import raw_merge
from lerobot_teleopit.data.raw_merge import merge_raw_datasets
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
            "timestamp": {"dtype": "float64", "shape": [], "units": "seconds"},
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


def _write_source(
    root: Path,
    episodes: list[tuple[int, str, str]],
    *,
    schema: dict[str, object] | None = None,
) -> None:
    (root / "data").mkdir(parents=True)
    (root / "videos" / "d435i_rgb").mkdir(parents=True)
    (root / "schema.json").write_text(
        json.dumps(schema or _source_schema(), ensure_ascii=False),
        encoding="utf-8",
    )
    entries = []
    for index, (frames, task, payload) in enumerate(episodes):
        stem = f"episode_{index:06d}"
        data_relative = f"data/{stem}.h5"
        video_relative = f"videos/d435i_rgb/{stem}.mp4"
        (root / data_relative).write_bytes(f"h5:{payload}".encode())
        (root / video_relative).write_bytes(f"mp4:{payload}".encode())
        entries.append(
            {
                "episode_index": index,
                "frames": frames,
                "task": task,
                "data": data_relative,
                "videos": {IMAGE_KEY: video_relative},
            }
        )
    (root / "episodes.jsonl").write_text(
        "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries),
        encoding="utf-8",
    )


def test_merges_raw_datasets_in_source_order(tmp_path: Path) -> None:
    source_a = tmp_path / "source-a"
    source_b = tmp_path / "source-b"
    output = tmp_path / "merged"
    _write_source(source_a, [(2, "拿起杯子", "a0"), (3, "place cup", "a1")])
    _write_source(source_b, [(5, "stack blocks", "b0")])

    report = merge_raw_datasets(
        source_roots=[source_a, source_b],
        output_root=output,
    )

    merged = SourceDataset.load(output)
    assert report["source_datasets"] == 2
    assert report["episodes"] == 3
    assert report["frames"] == 10
    assert [episode.index for episode in merged.episodes] == [0, 1, 2]
    assert [episode.frames for episode in merged.episodes] == [2, 3, 5]
    assert [episode.task for episode in merged.episodes] == [
        "拿起杯子",
        "place cup",
        "stack blocks",
    ]
    assert (output / "data" / "episode_000000.h5").read_bytes() == b"h5:a0"
    assert (output / "data" / "episode_000001.h5").read_bytes() == b"h5:a1"
    assert (output / "data" / "episode_000002.h5").read_bytes() == b"h5:b0"
    assert (output / "videos" / "d435i_rgb" / "episode_000002.mp4").read_bytes() == b"mp4:b0"
    assert (source_b / "data" / "episode_000000.h5").read_bytes() == b"h5:b0"
    assert json.loads((output / "schema.json").read_text()) == _source_schema()
    assert report["sources"][1]["output_episode_start"] == 2
    assert report["sources"][1]["output_episode_end"] == 2


def test_rejects_schema_mismatch_before_touching_output(tmp_path: Path) -> None:
    source_a = tmp_path / "source-a"
    source_b = tmp_path / "source-b"
    output = tmp_path / "merged"
    schema_b = _source_schema()
    schema_b["capture_profile"] = "different"
    _write_source(source_a, [(2, "task", "a")])
    _write_source(source_b, [(2, "task", "b")], schema=schema_b)
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("original", encoding="utf-8")

    with pytest.raises(ValueError, match="Source schema mismatch"):
        merge_raw_datasets(
            source_roots=[source_a, source_b],
            output_root=output,
            force=True,
        )

    assert sentinel.read_text(encoding="utf-8") == "original"


def test_nonempty_output_requires_force_and_force_replaces_it(tmp_path: Path) -> None:
    source_a = tmp_path / "source-a"
    source_b = tmp_path / "source-b"
    output = tmp_path / "merged"
    _write_source(source_a, [(1, "task a", "a")])
    _write_source(source_b, [(1, "task b", "b")])
    output.mkdir()
    sentinel = output / "old.txt"
    sentinel.write_text("old", encoding="utf-8")

    with pytest.raises(ValueError, match="pass --force"):
        merge_raw_datasets(source_roots=[source_a, source_b], output_root=output)
    assert sentinel.exists()

    merge_raw_datasets(
        source_roots=[source_a, source_b],
        output_root=output,
        force=True,
    )

    assert not sentinel.exists()
    assert len(SourceDataset.load(output).episodes) == 2
    assert not list(tmp_path.glob(".merged.previous-*"))


def test_copy_failure_preserves_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_a = tmp_path / "source-a"
    source_b = tmp_path / "source-b"
    output = tmp_path / "merged"
    _write_source(source_a, [(1, "task a", "a")])
    _write_source(source_b, [(1, "task b", "b")])
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("original", encoding="utf-8")
    real_copy2 = shutil.copy2

    def failing_copy(source: str | Path, destination: str | Path) -> str:
        if Path(source).suffix == ".mp4":
            raise OSError("simulated copy failure")
        return str(real_copy2(source, destination))

    monkeypatch.setattr(raw_merge.shutil, "copy2", failing_copy)

    with pytest.raises(OSError, match="simulated copy failure"):
        merge_raw_datasets(
            source_roots=[source_a, source_b],
            output_root=output,
            force=True,
        )

    assert sentinel.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.glob(".merged.merge-*"))


def test_rejects_duplicate_sources_and_output_overlap(tmp_path: Path) -> None:
    source_a = tmp_path / "source-a"
    source_b = tmp_path / "source-b"
    _write_source(source_a, [(1, "task a", "a")])
    _write_source(source_b, [(1, "task b", "b")])

    with pytest.raises(ValueError, match="must be unique"):
        merge_raw_datasets(
            source_roots=[source_a, source_a],
            output_root=tmp_path / "merged",
        )
    with pytest.raises(ValueError, match="must be separate"):
        merge_raw_datasets(
            source_roots=[source_a, source_b],
            output_root=source_a / "merged",
        )
