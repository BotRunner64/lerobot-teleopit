#!/usr/bin/env python3
"""Validate a generated Teleopit LeRobot dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lerobot_teleopit.data.validation import validate_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = validate_dataset(root=args.dataset_root, repo_id=args.repo_id)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
