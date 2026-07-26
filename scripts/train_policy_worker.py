#!/usr/bin/env python3
"""Run one Accelerate rank of the Teleopit LeRobot training worker."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from lerobot_teleopit.training.config import LOGGER_MODES, LOGGERS
from lerobot_teleopit.training.worker import run_training_worker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--teleopit-logger", choices=LOGGERS, required=True)
    parser.add_argument("--teleopit-logger-mode", choices=LOGGER_MODES, required=True)
    parser.add_argument("--teleopit-micro-batch-size", type=int, required=True)
    parser.add_argument(
        "--teleopit-gradient-accumulation-steps",
        type=int,
        required=True,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    worker_args, lerobot_args = build_parser().parse_known_args(argv)
    run_training_worker(
        logger=worker_args.teleopit_logger,
        logger_mode=worker_args.teleopit_logger_mode,
        micro_batch_size=worker_args.teleopit_micro_batch_size,
        gradient_accumulation_steps=(worker_args.teleopit_gradient_accumulation_steps),
        lerobot_args=lerobot_args,
    )


if __name__ == "__main__":
    main()
