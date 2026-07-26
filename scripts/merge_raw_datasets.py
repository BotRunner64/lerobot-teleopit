#!/usr/bin/env python3
"""Merge committed Teleopit raw datasets into one reindexed raw dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lerobot_teleopit.data.raw_merge import merge_raw_datasets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        dest="sources",
        type=Path,
        action="extend",
        nargs="+",
        required=True,
        help="Raw dataset roots; pass two or more paths",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if len(args.sources) < 2:
        parser.error("--source requires at least two dataset roots")
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    report = merge_raw_datasets(
        source_roots=args.sources,
        output_root=args.output,
        force=args.force,
    )
    print(
        f"Merged {report['source_datasets']} raw datasets: "
        f"{report['episodes']} episodes / {report['frames']} frames "
        f"to {report['output_root']}"
    )


if __name__ == "__main__":
    main()
