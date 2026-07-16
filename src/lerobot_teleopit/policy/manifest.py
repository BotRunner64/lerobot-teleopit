"""Deployable policy manifest tied to an ACT checkpoint signature."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from lerobot_teleopit.policy.base import (
    ACTION_DIM,
    ACTION_SCHEMA,
    DATASET_FPS,
    MAX_ACTION_HORIZON,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA,
)

MANIFEST_FILENAME = "policy_manifest.json"
EXPECTED_CHECKPOINT_FILES = {
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
}
MANIFEST_FIELDS = {
    "format",
    "observation_schema",
    "observation_dim",
    "action_schema",
    "action_dim",
    "dataset_repo_id",
    "dataset_fps",
    "chunk_size",
    "n_action_steps",
    "policy_type",
    "checkpoint_id",
    "lerobot_version",
}


@dataclass(frozen=True)
class PolicyManifest:
    dataset_repo_id: str
    chunk_size: int
    n_action_steps: int
    checkpoint_id: str
    lerobot_version: str
    observation_schema: str = OBSERVATION_SCHEMA
    observation_dim: int = OBSERVATION_DIM
    action_schema: str = ACTION_SCHEMA
    action_dim: int = ACTION_DIM
    dataset_fps: int = DATASET_FPS
    policy_type: str = "act"

    @classmethod
    def load(cls, checkpoint: str | Path) -> PolicyManifest:
        root = _checkpoint_root(checkpoint)
        path = root / MANIFEST_FILENAME
        if not path.is_file():
            raise ValueError(
                f"Missing {MANIFEST_FILENAME} in {root}; run `teleopit-act-manifest` first"
            )
        document = _read_json_object(path)
        if set(document) != MANIFEST_FIELDS:
            missing = sorted(MANIFEST_FIELDS - set(document))
            extra = sorted(set(document) - MANIFEST_FIELDS)
            raise ValueError(f"Policy manifest fields mismatch: missing={missing}, extra={extra}")
        if document["format"] != "lerobot-teleopit-policy-manifest":
            raise ValueError("Unsupported policy manifest format")
        manifest = cls(
            observation_schema=_string(document["observation_schema"], "observation_schema"),
            observation_dim=_integer(document["observation_dim"], "observation_dim"),
            action_schema=_string(document["action_schema"], "action_schema"),
            action_dim=_integer(document["action_dim"], "action_dim"),
            dataset_repo_id=_string(document["dataset_repo_id"], "dataset_repo_id"),
            dataset_fps=_integer(document["dataset_fps"], "dataset_fps"),
            chunk_size=_integer(document["chunk_size"], "chunk_size"),
            n_action_steps=_integer(document["n_action_steps"], "n_action_steps"),
            policy_type=_string(document["policy_type"], "policy_type"),
            checkpoint_id=_string(document["checkpoint_id"], "checkpoint_id"),
            lerobot_version=_string(document["lerobot_version"], "lerobot_version"),
        )
        manifest.validate(root)
        return manifest

    @classmethod
    def create(
        cls,
        checkpoint: str | Path,
        *,
        checkpoint_id: str,
        dataset_repo_id: str,
    ) -> PolicyManifest:
        root = _checkpoint_root(checkpoint)
        config = _validate_checkpoint_files(root)
        manifest = cls(
            dataset_repo_id=_string(dataset_repo_id, "dataset_repo_id"),
            chunk_size=_integer(config.get("chunk_size"), "config.chunk_size"),
            n_action_steps=_integer(config.get("n_action_steps"), "config.n_action_steps"),
            checkpoint_id=_string(checkpoint_id, "checkpoint_id"),
            lerobot_version=_installed_lerobot_version(),
        )
        manifest.validate(root)
        return manifest

    def validate(self, checkpoint: Path) -> None:
        config = _validate_checkpoint_files(checkpoint)
        expected = {
            "observation_schema": OBSERVATION_SCHEMA,
            "observation_dim": OBSERVATION_DIM,
            "action_schema": ACTION_SCHEMA,
            "action_dim": ACTION_DIM,
            "dataset_fps": DATASET_FPS,
            "policy_type": "act",
            "lerobot_version": _installed_lerobot_version(),
        }
        for field, expected_value in expected.items():
            actual = getattr(self, field)
            if actual != expected_value:
                raise ValueError(
                    f"Policy manifest {field} mismatch: expected {expected_value!r}, got {actual!r}"
                )
        if "/" not in self.dataset_repo_id:
            raise ValueError("dataset_repo_id must have the form '<owner>/<dataset>'")
        if not 1 <= self.chunk_size <= MAX_ACTION_HORIZON:
            raise ValueError(f"chunk_size must be in [1, {MAX_ACTION_HORIZON}]")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be in [1, chunk_size]")
        if config.get("chunk_size") != self.chunk_size:
            raise ValueError(
                f"Checkpoint chunk_size={config.get('chunk_size')!r} != manifest {self.chunk_size}"
            )
        if config.get("n_action_steps") != self.n_action_steps:
            raise ValueError(
                "Checkpoint n_action_steps="
                f"{config.get('n_action_steps')!r} != manifest {self.n_action_steps}"
            )
        if not self.checkpoint_id.strip():
            raise ValueError("checkpoint_id must not be empty")

    def write(self, checkpoint: str | Path, *, force: bool = False) -> Path:
        root = _checkpoint_root(checkpoint)
        path = root / MANIFEST_FILENAME
        if path.exists() and not force:
            raise ValueError(f"Manifest already exists: {path}; pass --force to replace it")
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    def to_dict(self) -> dict[str, object]:
        return {
            "format": "lerobot-teleopit-policy-manifest",
            "observation_schema": self.observation_schema,
            "observation_dim": self.observation_dim,
            "action_schema": self.action_schema,
            "action_dim": self.action_dim,
            "dataset_repo_id": self.dataset_repo_id,
            "dataset_fps": self.dataset_fps,
            "chunk_size": self.chunk_size,
            "n_action_steps": self.n_action_steps,
            "policy_type": self.policy_type,
            "checkpoint_id": self.checkpoint_id,
            "lerobot_version": self.lerobot_version,
        }


def _validate_checkpoint_files(root: Path) -> dict[str, Any]:
    missing = sorted(name for name in EXPECTED_CHECKPOINT_FILES if not (root / name).is_file())
    if missing:
        raise ValueError(f"Checkpoint is incomplete at {root}; missing={missing}")
    config = _read_json_object(root / "config.json")
    if config.get("type") != "act":
        raise ValueError(f"Checkpoint policy type must be 'act', got {config.get('type')!r}")
    input_features = config.get("input_features")
    expected_inputs = {
        "observation.images.d435i_rgb": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.state": {"type": "STATE", "shape": [68]},
    }
    if input_features != expected_inputs:
        raise ValueError(f"Checkpoint input_features do not match {OBSERVATION_SCHEMA}")
    if config.get("output_features") != {"action": {"type": "ACTION", "shape": [50]}}:
        raise ValueError(f"Checkpoint output_features do not match {ACTION_SCHEMA}")
    _validate_processor_steps(
        root / "policy_preprocessor.json",
        [
            "rename_observations_processor",
            "to_batch_processor",
            "device_processor",
            "normalizer_processor",
        ],
    )
    _validate_processor_steps(
        root / "policy_postprocessor.json",
        ["unnormalizer_processor", "device_processor"],
    )
    return config


def _validate_processor_steps(path: Path, expected_names: list[str]) -> None:
    document = _read_json_object(path)
    steps = document.get("steps")
    if not isinstance(steps, list):
        raise ValueError(f"Processor config {path} must contain a steps list")
    actual_names = [step.get("registry_name") if isinstance(step, dict) else None for step in steps]
    if actual_names != expected_names:
        raise ValueError(
            f"Processor steps in {path.name} must be {expected_names}, got {actual_names}"
        )
    for step in steps:
        state_file = step.get("state_file")
        if state_file is not None and (
            not isinstance(state_file, str) or not (path.parent / state_file).is_file()
        ):
            raise ValueError(f"Processor state file is missing for {path.name}: {state_file!r}")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return value


def _checkpoint_root(checkpoint: str | Path) -> Path:
    root = Path(checkpoint).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {root}")
    return root


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _installed_lerobot_version() -> str:
    try:
        return version("lerobot")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "LeRobot is required; install with `uv sync --extra dataset --extra train`"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach a checked ACT manifest to a checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = PolicyManifest.create(
        args.checkpoint,
        checkpoint_id=args.checkpoint_id,
        dataset_repo_id=args.dataset_repo_id,
    )
    path = manifest.write(args.checkpoint, force=args.force)
    print(path)


if __name__ == "__main__":
    main()
