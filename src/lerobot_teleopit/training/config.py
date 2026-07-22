"""Validated configuration for the unified Teleopit training launcher."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lerobot_teleopit.training.profiles import get_training_profile

LOGGERS = ("none", "wandb", "swanlab", "both")
LOGGER_MODES = ("online", "offline")
PRECISIONS = ("no", "fp16", "bf16")


@dataclass(frozen=True)
class DeviceSelection:
    """A CPU worker or an explicit set of CUDA device identifiers."""

    cpu: bool
    gpu_ids: tuple[int, ...] = ()

    @classmethod
    def parse(cls, value: str) -> DeviceSelection:
        spec = value.strip().lower()
        if spec == "cpu":
            return cls(cpu=True)

        fields = [field.strip() for field in spec.split(",")]
        if not fields or any(not field for field in fields):
            raise ValueError("--devices must be cpu or a comma-separated GPU list")
        try:
            gpu_ids = tuple(int(field) for field in fields)
        except ValueError as exc:
            raise ValueError("--devices must be cpu or a comma-separated GPU list") from exc
        if any(gpu_id < 0 for gpu_id in gpu_ids):
            raise ValueError("GPU identifiers in --devices must be non-negative")
        if len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError("GPU identifiers in --devices must be unique")
        return cls(cpu=False, gpu_ids=gpu_ids)

    @property
    def world_size(self) -> int:
        return 1 if self.cpu else len(self.gpu_ids)

    @property
    def display(self) -> str:
        return "cpu" if self.cpu else ",".join(str(gpu_id) for gpu_id in self.gpu_ids)


@dataclass(frozen=True)
class TrainConfig:
    policy_type: str
    policy_options: tuple[tuple[str, str], ...]
    dataset_root: Path
    dataset_repo_id: str
    output_dir: Path
    run_name: str
    steps: int
    chunk_size: int
    action_steps: int
    batch_size_per_device: int
    gradient_accumulation_steps: int
    workers_per_device: int
    save_every: int
    seed: int
    devices: DeviceSelection
    precision: str
    logger: str
    logger_mode: str
    project: str
    log_checkpoints: bool
    dry_run: bool = False

    def __post_init__(self) -> None:
        profile = get_training_profile(self.policy_type)
        _positive("steps", self.steps)
        _positive("chunk_size", self.chunk_size)
        _positive("action_steps", self.action_steps)
        _positive("batch_size_per_device", self.batch_size_per_device)
        _positive("gradient_accumulation_steps", self.gradient_accumulation_steps)
        _non_negative("workers_per_device", self.workers_per_device)
        _positive("save_every", self.save_every)
        if self.chunk_size > profile.max_chunk_size:
            raise ValueError(
                f"--chunk-size must be in [1, {profile.max_chunk_size}] for {profile.display_name}"
            )
        if self.action_steps > self.chunk_size:
            raise ValueError("--action-steps must not exceed --chunk-size")
        repo_id_parts = self.dataset_repo_id.split("/")
        if (
            len(repo_id_parts) != 2
            or any(not part or part != part.strip() for part in repo_id_parts)
        ):
            raise ValueError("--dataset-repo-id must have the form '<owner>/<dataset>'")
        if not self.run_name.strip() or "/" in self.run_name:
            raise ValueError("--run-name must be non-empty and must not contain '/'")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if self.devices.cpu and self.precision != "no":
            raise ValueError("CPU training requires --precision=no")
        if self.logger not in LOGGERS:
            raise ValueError(f"logger must be one of {LOGGERS}")
        if self.logger_mode not in LOGGER_MODES:
            raise ValueError(f"logger_mode must be one of {LOGGER_MODES}")
        if self.logger != "none" and not self.project.strip():
            raise ValueError("--project must not be empty when a logger is enabled")
        if self.log_checkpoints and self.logger not in {"wandb", "both"}:
            raise ValueError("--log-checkpoints requires --logger=wandb or --logger=both")

    @property
    def profile_name(self) -> str:
        return get_training_profile(self.policy_type).display_name

    @property
    def world_size(self) -> int:
        return self.devices.world_size

    @property
    def global_batch_size(self) -> int:
        return self.loader_batch_size_per_device * self.world_size

    @property
    def loader_batch_size_per_device(self) -> int:
        """Samples consumed per device for one optimizer update."""

        return self.batch_size_per_device * self.gradient_accumulation_steps

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints" / "last" / "pretrained_model"

    def validate_paths(self) -> None:
        if not self.dataset_root.is_dir() or not (
            self.dataset_root / "meta" / "info.json"
        ).is_file():
            raise ValueError(f"LeRobot dataset not found at: {self.dataset_root}")
        if self.output_dir.exists() and not self.dry_run:
            raise ValueError(f"Output already exists; choose a new directory: {self.output_dir}")

    def to_dict(self) -> dict[str, Any]:
        document = asdict(self)
        document["dataset_root"] = str(self.dataset_root)
        document["output_dir"] = str(self.output_dir)
        document["policy_options"] = dict(self.policy_options)
        document["devices"] = {
            "cpu": self.devices.cpu,
            "gpu_ids": list(self.devices.gpu_ids),
        }
        document["profile_name"] = self.profile_name
        document["world_size"] = self.world_size
        document["loader_batch_size_per_device"] = self.loader_batch_size_per_device
        document["global_batch_size"] = self.global_batch_size
        return document


def _positive(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"--{name.replace('_', '-')} must be a positive integer")


def _non_negative(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"--{name.replace('_', '-')} must be a non-negative integer")
