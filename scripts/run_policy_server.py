#!/usr/bin/env python3
"""Serve ReplayPolicy or a supported LeRobot checkpoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lerobot_teleopit.server.policy_server import serve_policy, validate_server_options


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("replay", "lerobot"), default="replay")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--repo-id")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=15)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--act-temporal-ensemble-coeff",
        type=float,
        default=0.01,
        help="ACT timestamp-aligned chunk ensemble coefficient (default: 0.01)",
    )
    parser.add_argument(
        "--no-act-temporal-ensemble",
        action="store_true",
        help="disable ACT temporal chunk aggregation for diagnosis",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        help="record exact policy requests and final action chunks under this directory",
    )
    parser.add_argument("--bind", default="tcp://127.0.0.1:5555")
    parser.add_argument("--log-level", default="INFO")
    return parser


def validate_backend_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    try:
        validate_server_options(
            backend=args.backend,
            dataset_root=args.dataset_root,
            repo_id=args.repo_id,
            checkpoint=args.checkpoint,
        )
    except ValueError as exc:
        parser.error(str(exc))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_backend_args(parser, args)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    serve_policy(
        backend=args.backend,
        bind=args.bind,
        dataset_root=args.dataset_root,
        repo_id=args.repo_id,
        episode=args.episode,
        start_frame=args.start_frame,
        chunk_size=args.chunk_size,
        checkpoint=args.checkpoint,
        device=args.device,
        act_temporal_ensemble_coeff=(
            None
            if args.no_act_temporal_ensemble
            else args.act_temporal_ensemble_coeff
        ),
        record_dir=args.record_dir,
    )


if __name__ == "__main__":
    main()
