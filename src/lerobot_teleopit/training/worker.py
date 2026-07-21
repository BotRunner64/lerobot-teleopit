"""Per-rank LeRobot training worker launched by Hugging Face Accelerate."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence

from lerobot_teleopit.training.config import LOGGER_MODES, LOGGERS


def is_main_process(environ: Mapping[str, str] | None = None) -> bool:
    values = os.environ if environ is None else environ
    rank = values.get("RANK", values.get("LOCAL_RANK", "0"))
    try:
        return int(rank) == 0
    except ValueError:
        return False


def configure_logger(logger: str, mode: str, *, main_process: bool | None = None) -> None:
    """Install SwanLab's W&B compatibility hook on global rank zero only."""

    if logger not in LOGGERS:
        raise ValueError(f"Unsupported logger: {logger}")
    if mode not in LOGGER_MODES:
        raise ValueError(f"Unsupported logger mode: {mode}")
    if logger not in {"swanlab", "both"}:
        return
    if main_process is None:
        main_process = is_main_process()
    if not main_process:
        return

    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError(
            "SwanLab tracking requires the train extra; run "
            "`uv sync --extra dataset --extra train`"
        ) from exc
    swanlab.sync_wandb(mode=mode, wandb_run=logger == "both")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--teleopit-logger", choices=LOGGERS, required=True)
    parser.add_argument("--teleopit-logger-mode", choices=LOGGER_MODES, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    worker_args, lerobot_args = _build_parser().parse_known_args(argv)
    configure_logger(worker_args.teleopit_logger, worker_args.teleopit_logger_mode)

    from lerobot.scripts.lerobot_train import main as lerobot_train_main

    sys.argv = [sys.argv[0], *lerobot_args]
    lerobot_train_main()


if __name__ == "__main__":
    main()
