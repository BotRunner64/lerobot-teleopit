"""Standalone structural validation for a generated LeRobot dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot_teleopit.contracts import ConversionSpec, ProtocolSpec
from lerobot_teleopit.data.converter import IMAGE_KEY, REPORT_FILENAME, _lerobot_types, _to_numpy


def validate_dataset(*, root: str | Path, repo_id: str) -> dict[str, int | str]:
    dataset_root = Path(root).expanduser().resolve()
    report_path = dataset_root / REPORT_FILENAME
    if not report_path.is_file():
        raise ValueError(f"Missing conversion report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_frames = int(report["frames"])
    expected_episodes = int(report["episodes"])
    expected_fps = int(report["fps"])
    if report.get("repo_id") != repo_id:
        raise ValueError(f"Report repo_id {report.get('repo_id')!r} != {repo_id!r}")
    if report.get("protocol_sha256") != ProtocolSpec.load().sha256:
        raise ValueError(
            "Conversion report protocol hash does not match the checked-in protocol spec"
        )
    if report.get("conversion_spec_sha256") != ConversionSpec.load().sha256:
        raise ValueError(
            "Conversion report conversion hash does not match the checked-in conversion spec"
        )

    LeRobotDataset, _ = _lerobot_types()
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=dataset_root,
        video_backend="pyav",
        return_uint8=True,
    )
    if len(dataset) != expected_frames or dataset.num_episodes != expected_episodes:
        raise ValueError(
            f"Dataset count mismatch: frames={len(dataset)}/{expected_frames}, "
            f"episodes={dataset.num_episodes}/{expected_episodes}"
        )
    if int(dataset.fps) != expected_fps:
        raise ValueError(f"Dataset fps={dataset.fps}, report fps={expected_fps}")
    for index in range(len(dataset)):
        item = dataset[index]
        action = _to_numpy(item["action"])
        state = _to_numpy(item["observation.state"])
        if action.shape != (50,) or state.shape != (68,):
            raise ValueError(f"Frame {index} has action={action.shape}, state={state.shape}")
        if tuple(item[IMAGE_KEY].shape) != (3, 480, 640):
            raise ValueError(f"Frame {index} has image shape {tuple(item[IMAGE_KEY].shape)}")
        if not np.all(np.isfinite(action)) or not np.all(np.isfinite(state)):
            raise ValueError(f"Frame {index} contains non-finite values")
    return {
        "status": "passed",
        "episodes": expected_episodes,
        "frames": expected_frames,
        "fps": expected_fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    args = parser.parse_args()
    result = validate_dataset(root=args.dataset_root, repo_id=args.repo_id)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
