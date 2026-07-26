#!/usr/bin/env python3
"""Convert a Teleopit HDF5/MP4 recording into a LeRobot Dataset v3."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lerobot_teleopit.data.converter import convert_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="HDF5 preparation and video decoder threads (default: 4)",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    report = convert_dataset(
        source_root=args.source,
        output_root=args.output,
        repo_id=args.repo_id,
        force=args.force,
        workers=args.workers,
    )
    print(
        f"Converted {report['episodes']} episodes / {report['frames']} frames "
        f"to {report['output_root']}"
    )


if __name__ == "__main__":
    main()
