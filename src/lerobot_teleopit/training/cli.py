"""Launch reproducible ACT or GR00T training through one Teleopit interface."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from lerobot_teleopit.policy.manifest import PolicyManifest
from lerobot_teleopit.training.config import (
    LOGGER_MODES,
    LOGGERS,
    PRECISIONS,
    DeviceSelection,
    TrainConfig,
)
from lerobot_teleopit.training.profiles import (
    get_training_profile,
    supported_training_policies,
)

_POLICY_OPTION_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")
_RESERVED_POLICY_OPTIONS = {
    "type",
    "device",
    "chunk_size",
    "n_action_steps",
    "push_to_hub",
    "max_steps",
}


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
    base = Path.cwd() if cwd is None else cwd
    profile = get_training_profile(args.policy)
    dataset_root = _absolute_path(args.dataset_root, base)
    dataset_name = dataset_root.name
    steps = args.steps if args.steps is not None else profile.default_steps
    chunk_size = (
        args.chunk_size if args.chunk_size is not None else profile.default_chunk_size
    )
    action_steps = (
        args.action_steps if args.action_steps is not None else profile.default_action_steps
    )
    dataset_repo_id = args.dataset_repo_id or f"local/{dataset_name}"
    run_name = args.run_name or f"{args.policy}_{dataset_name}_h{chunk_size}_{steps}"
    output_dir = args.output_dir or Path("outputs/train") / run_name

    policy_options = profile.resolve_policy_options(parse_policy_overrides(args.policy_arg))
    config = TrainConfig(
        policy_type=args.policy,
        policy_options=policy_options,
        dataset_root=dataset_root,
        dataset_repo_id=dataset_repo_id,
        output_dir=_absolute_path(output_dir, base),
        run_name=run_name,
        steps=steps,
        chunk_size=chunk_size,
        action_steps=action_steps,
        batch_size_per_device=(
            args.batch_size_per_device
            if args.batch_size_per_device is not None
            else profile.default_batch_size
        ),
        gradient_accumulation_steps=(
            args.gradient_accumulation_steps
            if args.gradient_accumulation_steps is not None
            else profile.default_gradient_accumulation_steps
        ),
        workers_per_device=(
            args.workers_per_device
            if args.workers_per_device is not None
            else profile.default_workers
        ),
        save_every=(
            args.save_every if args.save_every is not None else profile.default_save_every
        ),
        seed=args.seed,
        devices=DeviceSelection.parse(args.devices),
        precision=args.precision,
        logger=args.logger,
        logger_mode=args.logger_mode,
        project=args.project or profile.default_project,
        log_checkpoints=args.log_checkpoints,
        dry_run=args.dry_run,
    )
    config.validate_paths()
    return config


def parse_policy_overrides(values: Sequence[str]) -> tuple[tuple[str, str], ...]:
    options: dict[str, str] = {}
    for item in values:
        name, separator, value = item.partition("=")
        if not separator or not value or not _POLICY_OPTION_PATTERN.fullmatch(name):
            raise ValueError(f"--policy-arg must have the form NAME=VALUE, got {item!r}")
        if name in _RESERVED_POLICY_OPTIONS:
            raise ValueError(f"--policy-arg {name!r} is managed by the unified launcher")
        if name in options:
            raise ValueError(f"Duplicate --policy-arg for {name!r}")
        options[name] = value
    return tuple(options.items())


def build_launch_command(
    config: TrainConfig,
    *,
    python_executable: str | Path | None = None,
) -> list[str]:
    executable = str(python_executable or sys.executable)
    command = [
        executable,
        "-m",
        "accelerate.commands.launch",
        f"--num_processes={config.world_size}",
        "--num_machines=1",
        f"--mixed_precision={config.precision}",
        "--dynamo_backend=no",
    ]
    if config.devices.cpu:
        command.extend(["--cpu", "--num_cpu_threads_per_process=1"])
    else:
        if config.world_size > 1:
            command.append("--multi_gpu")
        command.append(f"--gpu_ids={config.devices.display}")

    command.extend(
        [
            "-m",
            "lerobot_teleopit.training.worker",
            f"--teleopit-logger={config.logger}",
            f"--teleopit-logger-mode={config.logger_mode}",
            f"--teleopit-micro-batch-size={config.batch_size_per_device}",
            f"--teleopit-gradient-accumulation-steps={config.gradient_accumulation_steps}",
            f"--dataset.repo_id={config.dataset_repo_id}",
            f"--dataset.root={config.dataset_root}",
            "--dataset.video_backend=pyav",
            "--dataset.return_uint8=true",
            f"--policy.type={config.policy_type}",
            f"--policy.device={'cpu' if config.devices.cpu else 'cuda'}",
            f"--policy.chunk_size={config.chunk_size}",
            f"--policy.n_action_steps={config.action_steps}",
            "--policy.push_to_hub=false",
        ]
    )
    command.extend(f"--policy.{name}={value}" for name, value in config.policy_options)
    profile = get_training_profile(config.policy_type)
    if profile.training_steps_field is not None:
        command.append(f"--policy.{profile.training_steps_field}={config.steps}")
    command.extend(
        [
            f"--output_dir={config.output_dir}",
            f"--job_name={config.run_name}",
            f"--batch_size={config.loader_batch_size_per_device}",
            f"--steps={config.steps}",
            f"--num_workers={config.workers_per_device}",
            f"--seed={config.seed}",
            "--log_freq=100",
            "--env_eval_freq=0",
            "--eval_steps=0",
            "--dataset.eval_split=0.0",
            "--save_checkpoint=true",
            f"--save_freq={config.save_every}",
            f"--wandb.enable={_bool(config.logger != 'none')}",
            f"--wandb.disable_artifact={_bool(not config.log_checkpoints)}",
        ]
    )
    if config.logger in {"swanlab", "both"}:
        # LeRobot 0.6 generates tags using W&B's 64-character limit, while
        # SwanLab 0.9 accepts at most 20 characters per tag. The complete
        # configuration is still logged, so omit only the incompatible tags.
        command.append("--wandb.add_tags=false")
    if config.logger != "none":
        wandb_mode = "offline" if config.logger == "swanlab" else config.logger_mode
        command.extend(
            [
                f"--wandb.project={config.project}",
                f"--wandb.mode={wandb_mode}",
            ]
        )
    return command


def execute(
    config: TrainConfig,
    *,
    runner: Callable[..., Any] = subprocess.run,
    python_executable: str | Path | None = None,
) -> Path | None:
    command = build_launch_command(config, python_executable=python_executable)
    _print_summary(config)
    if config.dry_run:
        print("Launch command:")
        print(shlex.join(command))
        return None

    sys.stdout.flush()
    runner(command, check=True)
    resolved_path = config.output_dir / "teleopit_train_config.json"
    resolved_path.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")

    manifest = PolicyManifest.create(
        config.checkpoint_dir,
        checkpoint_id=f"{config.run_name}-step-{config.steps}",
        dataset_repo_id=config.dataset_repo_id,
    )
    manifest_path = manifest.write(config.checkpoint_dir)
    print(f"Training complete; manifest: {manifest_path}")
    return manifest_path


def _print_summary(config: TrainConfig) -> None:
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
    print(
        f"  steps: {config.steps}, horizon: {config.chunk_size}, precision: {config.precision}"
    )
    logger = config.logger
    if logger != "none":
        logger = f"{logger} ({config.logger_mode})"
    print(f"  logger: {logger}")


def _absolute_path(path: Path, base: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (base / expanded).resolve()


def _bool(value: bool) -> str:
    return "true" if value else "false"


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        execute(config)
    except subprocess.CalledProcessError as exc:
        print(f"Training failed with exit code {exc.returncode}", file=sys.stderr)
        raise SystemExit(exc.returncode) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
