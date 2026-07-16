"""Deployable policy manifest tied to the protocol and model signature."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from lerobot_teleopit.contracts import ProtocolSpec

MANIFEST_FILENAME = "policy_manifest.json"
EXPECTED_CHECKPOINT_FILES = {
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
}
MANIFEST_FIELDS = {
    "format",
    "manifest_version",
    "protocol_version",
    "protocol_sha256",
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
    protocol_version: int
    protocol_sha256: str
    dataset_repo_id: str
    chunk_size: int
    n_action_steps: int
    checkpoint_id: str
    lerobot_version: str
    observation_schema: str = "teleopit-g1-state-v1"
    observation_dim: int = 68
    action_schema: str = "teleopit-g1-reference-v1"
    action_dim: int = 50
    dataset_fps: int = 30
    policy_type: str = "act"

    @classmethod
    def load(
        cls,
        checkpoint: str | Path,
        protocol_spec: ProtocolSpec | None = None,
    ) -> PolicyManifest:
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
        if _integer(document["manifest_version"], "manifest_version") != 1:
            raise ValueError("Only policy manifest version 1 is supported")
        manifest = cls(
            protocol_version=_integer(document["protocol_version"], "protocol_version"),
            protocol_sha256=_string(document["protocol_sha256"], "protocol_sha256"),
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
        manifest.validate(root, protocol_spec or ProtocolSpec.load())
        return manifest

    @classmethod
    def create(
        cls,
        checkpoint: str | Path,
        *,
        checkpoint_id: str,
        dataset_repo_id: str,
        protocol_spec: ProtocolSpec | None = None,
    ) -> PolicyManifest:
        root = _checkpoint_root(checkpoint)
        spec = protocol_spec or ProtocolSpec.load()
        config = _validate_checkpoint_files(root)
        manifest = cls(
            protocol_version=spec.version,
            protocol_sha256=spec.sha256,
            dataset_repo_id=_string(dataset_repo_id, "dataset_repo_id"),
            chunk_size=_integer(config.get("chunk_size"), "config.chunk_size"),
            n_action_steps=_integer(config.get("n_action_steps"), "config.n_action_steps"),
            checkpoint_id=_string(checkpoint_id, "checkpoint_id"),
            lerobot_version=_installed_lerobot_version(),
        )
        manifest.validate(root, spec)
        return manifest

    def validate(self, checkpoint: Path, protocol_spec: ProtocolSpec) -> None:
        config = _validate_checkpoint_files(checkpoint)
        expected = {
            "protocol_version": protocol_spec.version,
            "protocol_sha256": protocol_spec.sha256,
            "observation_schema": "teleopit-g1-state-v1",
            "observation_dim": 68,
            "action_schema": "teleopit-g1-reference-v1",
            "action_dim": 50,
            "dataset_fps": 30,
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
        if not 1 <= self.chunk_size <= protocol_spec.limits["max_action_horizon"]:
            raise ValueError(
                f"chunk_size must be in [1, {protocol_spec.limits['max_action_horizon']}]"
            )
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
            "manifest_version": 1,
            "protocol_version": self.protocol_version,
            "protocol_sha256": self.protocol_sha256,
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
        raise ValueError("Checkpoint input_features do not match teleopit-g1-state-v1")
    if config.get("output_features") != {"action": {"type": "ACTION", "shape": [50]}}:
        raise ValueError("Checkpoint output_features do not match teleopit-g1-reference-v1")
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
    parser.add_argument("--protocol-spec", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    spec = ProtocolSpec.load(args.protocol_spec)
    manifest = PolicyManifest.create(
        args.checkpoint,
        checkpoint_id=args.checkpoint_id,
        dataset_repo_id=args.dataset_repo_id,
        protocol_spec=spec,
    )
    path = manifest.write(args.checkpoint, force=args.force)
    print(path)


if __name__ == "__main__":
    main()
