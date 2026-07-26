"""Core configuration and launch logic for Teleopit policy training."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from lerobot_teleopit.policy.manifest import PolicyManifest
from lerobot_teleopit.training.config import (
    DeviceSelection,
    TrainConfig,
)
from lerobot_teleopit.training.profiles import get_training_profile

_POLICY_OPTION_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")
_RESERVED_POLICY_OPTIONS = {
    "type",
    "device",
    "chunk_size",
    "n_action_steps",
    "push_to_hub",
    "max_steps",
}


def resolve_train_config(
    *,
    policy_type: str,
    dataset_root: str | Path,
    devices: str,
    dataset_repo_id: str | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    steps: int | None = None,
    batch_size_per_device: int | None = None,
    gradient_accumulation_steps: int | None = None,
    workers_per_device: int | None = None,
    save_every: int | None = None,
    seed: int = 1000,
    chunk_size: int | None = None,
    action_steps: int | None = None,
    policy_args: Sequence[str] = (),
    precision: str = "no",
    logger: str = "none",
    logger_mode: str = "online",
    project: str | None = None,
    log_checkpoints: bool = False,
    dry_run: bool = False,
    cwd: Path | None = None,
) -> TrainConfig:
    base = Path.cwd() if cwd is None else cwd
    profile = get_training_profile(policy_type)
    dataset_path = _absolute_path(Path(dataset_root), base)
    dataset_name = dataset_path.name
    resolved_steps = steps if steps is not None else profile.default_steps
    resolved_chunk_size = chunk_size if chunk_size is not None else profile.default_chunk_size
    resolved_action_steps = (
        action_steps if action_steps is not None else profile.default_action_steps
    )
    resolved_repo_id = dataset_repo_id or f"local/{dataset_name}"
    resolved_run_name = (
        run_name or f"{policy_type}_{dataset_name}_h{resolved_chunk_size}_{resolved_steps}"
    )
    resolved_output_dir = (
        Path(output_dir) if output_dir is not None else Path("outputs/train") / resolved_run_name
    )

    policy_options = profile.resolve_policy_options(parse_policy_overrides(policy_args))
    config = TrainConfig(
        policy_type=policy_type,
        policy_options=policy_options,
        dataset_root=dataset_path,
        dataset_repo_id=resolved_repo_id,
        output_dir=_absolute_path(resolved_output_dir, base),
        run_name=resolved_run_name,
        steps=resolved_steps,
        chunk_size=resolved_chunk_size,
        action_steps=resolved_action_steps,
        batch_size_per_device=(
            batch_size_per_device
            if batch_size_per_device is not None
            else profile.default_batch_size
        ),
        gradient_accumulation_steps=(
            gradient_accumulation_steps
            if gradient_accumulation_steps is not None
            else profile.default_gradient_accumulation_steps
        ),
        workers_per_device=(
            workers_per_device if workers_per_device is not None else profile.default_workers
        ),
        save_every=save_every if save_every is not None else profile.default_save_every,
        seed=seed,
        devices=DeviceSelection.parse(devices),
        precision=precision,
        logger=logger,
        logger_mode=logger_mode,
        project=project or profile.default_project,
        log_checkpoints=log_checkpoints,
        dry_run=dry_run,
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
    worker_script: str | Path,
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
            str(worker_script),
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
    worker_script: str | Path,
    runner: Callable[..., Any] = subprocess.run,
    python_executable: str | Path | None = None,
) -> Path | None:
    command = build_launch_command(
        config,
        worker_script=worker_script,
        python_executable=python_executable,
    )
    if config.dry_run:
        return None

    runner(command, check=True)
    resolved_path = config.output_dir / "teleopit_train_config.json"
    resolved_path.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")

    manifest = PolicyManifest.create(
        config.checkpoint_dir,
        checkpoint_id=f"{config.run_name}-step-{config.steps}",
        dataset_repo_id=config.dataset_repo_id,
    )
    manifest_path = manifest.write(config.checkpoint_dir)
    return manifest_path


def _absolute_path(path: Path, base: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (base / expanded).resolve()


def _bool(value: bool) -> str:
    return "true" if value else "false"
