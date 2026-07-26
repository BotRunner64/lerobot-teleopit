"""Core per-rank LeRobot training integration used by Hugging Face Accelerate."""

from __future__ import annotations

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


def read_int_option(arguments: Sequence[str], name: str) -> int:
    prefix = f"{name}="
    for index, argument in enumerate(arguments):
        if argument.startswith(prefix):
            value = argument.removeprefix(prefix)
            break
        if argument == name and index + 1 < len(arguments):
            value = arguments[index + 1]
            break
    else:
        raise ValueError(f"Missing required LeRobot option {name}")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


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
    loader_batch_size = read_int_option(lerobot_args, "--batch_size")
    expected_loader_batch_size = micro_batch_size * gradient_accumulation_steps
    if loader_batch_size != expected_loader_batch_size:
        raise ValueError(
            "LeRobot --batch_size must equal Teleopit micro-batch size x gradient "
            f"accumulation steps ({expected_loader_batch_size}), got {loader_batch_size}"
        )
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
