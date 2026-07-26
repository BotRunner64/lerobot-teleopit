#!/usr/bin/env python3
"""Attach a checked manifest to a supported LeRobot checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot_teleopit.policy.manifest import PolicyManifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest = PolicyManifest.create(
        args.checkpoint,
        checkpoint_id=args.checkpoint_id,
        dataset_repo_id=args.dataset_repo_id,
    )
    print(manifest.write(args.checkpoint, force=args.force))


if __name__ == "__main__":
    main()
