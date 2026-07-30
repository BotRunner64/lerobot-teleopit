"""Core per-rank LeRobot training integration used by Hugging Face Accelerate."""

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


def run_training_worker(
    *,
    logger: str,
    logger_mode: str,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    lerobot_args: Sequence[str],
) -> None:
    configure_logger(logger, logger_mode)
    import lerobot.scripts.lerobot_train as lerobot_train

    if micro_batch_size <= 0:
        raise ValueError("--teleopit-micro-batch-size must be positive")
    if gradient_accumulation_steps <= 0:
        raise ValueError("--teleopit-gradient-accumulation-steps must be positive")

    # Install the action representation on the real LeRobot pipeline before
    # gradient accumulation wraps that pipeline in MicrobatchingPreprocessor.
    from lerobot_teleopit.training.chunk_relative import install_chunk_relative_training

    install_chunk_relative_training(lerobot_train)
    if gradient_accumulation_steps > 1:
        from lerobot_teleopit.training.gradient_accumulation import (
            install_gradient_accumulation,
        )

        install_gradient_accumulation(
            lerobot_train,
            micro_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
        )

    sys.argv = [sys.argv[0], *lerobot_args]
    lerobot_train.main()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--teleopit-logger", choices=LOGGERS, required=True)
    parser.add_argument("--teleopit-logger-mode", choices=LOGGER_MODES, required=True)
    parser.add_argument("--teleopit-micro-batch-size", type=int, required=True)
    parser.add_argument("--teleopit-gradient-accumulation-steps", type=int, required=True)
    worker_args, lerobot_args = parser.parse_known_args(argv)
    run_training_worker(
        logger=worker_args.teleopit_logger,
        logger_mode=worker_args.teleopit_logger_mode,
        micro_batch_size=worker_args.teleopit_micro_batch_size,
        gradient_accumulation_steps=worker_args.teleopit_gradient_accumulation_steps,
        lerobot_args=lerobot_args,
    )


if __name__ == "__main__":
    main()
