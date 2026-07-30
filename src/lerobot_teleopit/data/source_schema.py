"""Strict reader for committed Teleopit HDF5 recording manifests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMAGE_KEY = "observation.images.d435i_rgb"
HAND_STATE_KEY = "observation.state.hand"
NECK_STATE_KEY = "observation.state.neck"
EXPECTED_SOURCE = {
    "format": "teleopit_hdf5",
    "version": 4,
    "fps": 30,
    "robot_type": "unitree_g1_29dof",
    "hand_type": "linkerhand_o6",
    "neck_type": "openneck",
}
REQUIRED_FEATURES = {
    "frame_index": ("int64", []),
    "timestamp": ("float64", []),
    "observation.state": ("float32", [68]),
    HAND_STATE_KEY: ("float32", [12]),
    NECK_STATE_KEY: ("float32", [2]),
    "observation.mode": ("int8", []),
    "action": ("float32", [36]),
    "action.hand": ("float32", [12]),
    "action.neck": ("float32", [2]),
    IMAGE_KEY: ("video", [480, 640, 3]),
}


@dataclass(frozen=True)
class SourceEpisode:
    index: int
    frames: int
    task: str
    data_path: Path
    video_path: Path


@dataclass(frozen=True)
class SourceDataset:
    root: Path
    schema_path: Path
    manifest_path: Path
    schema: dict[str, Any]
    episodes: tuple[SourceEpisode, ...]

    @property
    def fps(self) -> int:
        return int(self.schema["fps"])

    @property
    def total_frames(self) -> int:
        return sum(episode.frames for episode in self.episodes)

    @classmethod
    def load(cls, root: str | Path) -> SourceDataset:
        source_root = Path(root).expanduser().resolve()
        schema_path = source_root / "schema.json"
        manifest_path = source_root / "episodes.jsonl"
        if not schema_path.is_file():
            raise ValueError(f"Missing Teleopit source schema: {schema_path}")
        if not manifest_path.is_file():
            raise ValueError(f"Missing Teleopit episode manifest: {manifest_path}")
        schema = _load_schema(schema_path)
        _validate_schema(schema)
        episodes = _load_manifest(source_root, manifest_path)
        _validate_committed_files(source_root, episodes)
        return cls(
            root=source_root,
            schema_path=schema_path,
            manifest_path=manifest_path,
            schema=schema,
            episodes=tuple(episodes),
        )


def _load_schema(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Teleopit source schema {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Teleopit source schema must be a JSON object: {path}")
    return value


def _validate_schema(schema: dict[str, Any]) -> None:
    for key, expected in EXPECTED_SOURCE.items():
        actual = schema.get(key)
        if actual != expected:
            raise ValueError(f"Unsupported source {key}: expected {expected!r}, got {actual!r}")

    features = schema.get("features")
    if not isinstance(features, dict):
        raise ValueError("Source schema features must be an object")
    missing = sorted(set(REQUIRED_FEATURES) - set(features))
    extra = sorted(set(features) - set(REQUIRED_FEATURES))
    if missing or extra:
        raise ValueError(f"Source feature set mismatch: missing={missing}, extra={extra}")
    for name, (expected_dtype, expected_shape) in REQUIRED_FEATURES.items():
        feature = features[name]
        if not isinstance(feature, dict):
            raise ValueError(f"Source feature {name!r} must be an object")
        if feature.get("dtype") != expected_dtype or feature.get("shape") != expected_shape:
            raise ValueError(
                f"Source feature {name!r} expected dtype={expected_dtype!r}, "
                f"shape={expected_shape}; got dtype={feature.get('dtype')!r}, "
                f"shape={feature.get('shape')!r}"
            )

    state_groups = features["observation.state"].get("groups")
    expected_state_groups = {
        "joint_pos": [0, 29],
        "joint_vel": [29, 58],
        "base_quat_wxyz": [58, 62],
        "base_ang_vel": [62, 65],
        "projected_gravity": [65, 68],
    }
    if state_groups != expected_state_groups:
        raise ValueError("Source observation.state groups do not match the expected G1 layout")
    action_groups = features["action"].get("groups")
    if action_groups != {
        "root_pos": [0, 3],
        "root_quat_wxyz": [3, 7],
        "reference_joint_pos": [7, 36],
    }:
        raise ValueError("Source action groups do not match the 36D G1 reference layout")
    hand_state = features[HAND_STATE_KEY]
    if hand_state.get("groups") != {
        "left_hand_state": [0, 6],
        "right_hand_state": [6, 12],
    }:
        raise ValueError("Source hand-state groups do not match the LinkerHand O6 layout")
    if not isinstance(hand_state.get("names"), list) or len(hand_state["names"]) != 12:
        raise ValueError("Source observation.state.hand must define 12 names")
    neck_state = features[NECK_STATE_KEY]
    if neck_state.get("names") != ["yaw_deg", "pitch_deg"]:
        raise ValueError("Source observation.state.neck names must be ['yaw_deg', 'pitch_deg']")
    if neck_state.get("units") != "degrees":
        raise ValueError("Source observation.state.neck units must be physical degrees")
    if features["action.neck"].get("names") != ["yaw_deg", "pitch_deg"]:
        raise ValueError("Source action.neck names must be ['yaw_deg', 'pitch_deg']")
    if features["action.neck"].get("units") != "degrees":
        raise ValueError("Source action.neck units must be physical degrees")
    if features[IMAGE_KEY].get("names") != ["height", "width", "channel"]:
        raise ValueError(f"Source {IMAGE_KEY} must use HWC ordering")


def _safe_source_path(root: Path, relative: object, *, field: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Manifest {field} must be a non-empty relative path")
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise ValueError(f"Manifest {field} must be relative, got {relative!r}")
    resolved = (root / relative_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Manifest {field} escapes the source root: {relative!r}") from exc
    if not resolved.is_file():
        raise ValueError(f"Manifest {field} references a missing file: {relative!r}")
    return resolved


def _load_manifest(root: Path, path: Path) -> list[SourceEpisode]:
    episodes: list[SourceEpisode] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            entry = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry at {path}:{line_number} must be an object")
        expected_index = len(episodes)
        if entry.get("episode_index") != expected_index:
            raise ValueError(
                f"Manifest indices must be contiguous from zero; line {line_number} "
                f"expected {expected_index}, got {entry.get('episode_index')!r}"
            )
        frames = entry.get("frames")
        if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
            raise ValueError(f"Manifest frames at line {line_number} must be a positive integer")
        task = entry.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError(f"Manifest task at line {line_number} must be a non-empty string")
        videos = entry.get("videos")
        if not isinstance(videos, dict) or set(videos) != {IMAGE_KEY}:
            raise ValueError(
                f"Manifest videos at line {line_number} must contain only {IMAGE_KEY!r}"
            )
        episodes.append(
            SourceEpisode(
                index=expected_index,
                frames=frames,
                task=task.strip(),
                data_path=_safe_source_path(root, entry.get("data"), field="data"),
                video_path=_safe_source_path(root, videos[IMAGE_KEY], field=f"videos.{IMAGE_KEY}"),
            )
        )
    if not episodes:
        raise ValueError(f"Teleopit source manifest contains no committed episodes: {path}")
    return episodes


def _validate_committed_files(root: Path, episodes: list[SourceEpisode]) -> None:
    committed_data = {episode.data_path for episode in episodes}
    committed_video = {episode.video_path for episode in episodes}
    actual_data = {path.resolve() for path in (root / "data").glob("episode_*.h5")}
    actual_video = {
        path.resolve() for path in (root / "videos" / "d435i_rgb").glob("episode_*.mp4")
    }
    if actual_data != committed_data:
        raise ValueError(
            "Committed HDF5 files do not match episodes.jsonl: "
            f"unreferenced={sorted(map(str, actual_data - committed_data))}, "
            f"missing={sorted(map(str, committed_data - actual_data))}"
        )
    if actual_video != committed_video:
        raise ValueError(
            "Committed MP4 files do not match episodes.jsonl: "
            f"unreferenced={sorted(map(str, actual_video - committed_video))}, "
            f"missing={sorted(map(str, committed_video - actual_video))}"
        )
