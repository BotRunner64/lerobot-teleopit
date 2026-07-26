#!/usr/bin/env python3
"""Launch reproducible ACT or GR00T training through one Teleopit interface."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from lerobot_teleopit.training.config import (
    LOGGER_MODES,
    LOGGERS,
    PRECISIONS,
    TrainConfig,
)
from lerobot_teleopit.training.launcher import (
    build_launch_command,
    execute,
    resolve_train_config,
)
from lerobot_teleopit.training.profiles import supported_training_policies

WORKER_SCRIPT = Path(__file__).with_name("train_policy_worker.py").resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=supported_training_policies(), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-repo-id")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-name")

    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size-per-device", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--workers-per-device", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--seed", type=int, default=1000)

    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--action-steps", type=int)
    parser.add_argument(
        "--policy-arg",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override one model-specific LeRobot policy field; may be repeated",
    )

    parser.add_argument(
        "--devices",
        required=True,
        help="cpu or comma-separated CUDA device identifiers",
    )
    parser.add_argument("--precision", choices=PRECISIONS, default="no")
    parser.add_argument("--logger", choices=LOGGERS, default="none")
    parser.add_argument("--logger-mode", choices=LOGGER_MODES, default="online")
    parser.add_argument("--project")
    parser.add_argument("--log-checkpoints", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace, *, cwd: Path | None = None) -> TrainConfig:
    return resolve_train_config(
        policy_type=args.policy,
        dataset_root=args.dataset_root,
        devices=args.devices,
        dataset_repo_id=args.dataset_repo_id,
        output_dir=args.output_dir,
        run_name=args.run_name,
        steps=args.steps,
        batch_size_per_device=args.batch_size_per_device,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        workers_per_device=args.workers_per_device,
        save_every=args.save_every,
        seed=args.seed,
        chunk_size=args.chunk_size,
        action_steps=args.action_steps,
        policy_args=args.policy_arg,
        precision=args.precision,
        logger=args.logger,
        logger_mode=args.logger_mode,
        project=args.project,
        log_checkpoints=args.log_checkpoints,
        dry_run=args.dry_run,
        cwd=cwd,
    )


def print_summary(config: TrainConfig) -> None:
    print(f"Training {config.profile_name} policy")
    print(f"  dataset: {config.dataset_root} ({config.dataset_repo_id})")
    print(f"  output: {config.output_dir}")
    print(f"  devices: {config.devices.display} (world size {config.world_size})")
    print(
        "  batch: "
        f"micro {config.batch_size_per_device} per device x "
        f"accumulation {config.gradient_accumulation_steps} x world {config.world_size} "
        f"= {config.global_batch_size} effective"
    )
    print(f"  steps: {config.steps}, horizon: {config.chunk_size}, precision: {config.precision}")
    logger = config.logger
    if logger != "none":
        logger = f"{logger} ({config.logger_mode})"
    print(f"  logger: {logger}")


def run(
    config: TrainConfig,
    *,
    python_executable: str | Path | None = None,
) -> Path | None:
    print_summary(config)
    if config.dry_run:
        command = build_launch_command(
            config,
            worker_script=WORKER_SCRIPT,
            python_executable=python_executable,
        )
        print("Launch command:")
        print(shlex.join(command))
        return None

    sys.stdout.flush()
    manifest_path = execute(
        config,
        worker_script=WORKER_SCRIPT,
        python_executable=python_executable,
    )
    print(f"Training complete; manifest: {manifest_path}")
    return manifest_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(config_from_args(args))
    except subprocess.CalledProcessError as exc:
        print(f"Training failed with exit code {exc.returncode}", file=sys.stderr)
        raise SystemExit(exc.returncode) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
