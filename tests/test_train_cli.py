from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot_teleopit.training import cli
from lerobot_teleopit.training.config import ActTrainConfig, DeviceSelection


def _dataset(root: Path) -> Path:
    dataset = root / "teleopit_v3"
    meta = dataset / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text("{}\n", encoding="utf-8")
    return dataset


def _config(tmp_path: Path, **overrides: object) -> ActTrainConfig:
    values: dict[str, object] = {
        "dataset_root": _dataset(tmp_path),
        "dataset_repo_id": "local/teleopit_v3",
        "output_dir": tmp_path / "output",
        "run_name": "act_teleopit_v3_h50_10",
        "steps": 10,
        "chunk_size": 50,
        "action_steps": 3,
        "batch_size_per_device": 8,
        "workers_per_device": 4,
        "save_every": 5,
        "seed": 1000,
        "devices": DeviceSelection.parse("0"),
        "precision": "no",
        "logger": "none",
        "logger_mode": "online",
        "project": "teleopit-act",
        "log_checkpoints": False,
        "vision_backbone": "resnet18",
        "pretrained_backbone_weights": cli.DEFAULT_BACKBONE_WEIGHTS,
        "dry_run": False,
    }
    values.update(overrides)
    return ActTrainConfig(**values)  # type: ignore[arg-type]


def test_named_arguments_resolve_defaults(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    args = cli.build_parser().parse_args(
        ["--dataset-root", str(dataset), "--devices", "0,2", "--steps", "20"]
    )

    config = cli.config_from_args(args, cwd=tmp_path)

    assert config.dataset_repo_id == "local/teleopit_v3"
    assert config.run_name == "act_teleopit_v3_h50_20"
    assert config.devices.gpu_ids == (0, 2)
    assert config.world_size == 2
    assert config.global_batch_size == 16


def test_multi_gpu_command_uses_one_process_per_explicit_device(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        devices=DeviceSelection.parse("1,3"),
        logger="swanlab",
        logger_mode="online",
    )

    command = cli.build_launch_command(config, python_executable="python-test")

    assert command[:3] == ["python-test", "-m", "accelerate.commands.launch"]
    assert "--num_processes=2" in command
    assert "--multi_gpu" in command
    assert "--gpu_ids=1,3" in command
    assert "--batch_size=8" in command
    assert "--wandb.enable=true" in command
    assert "--wandb.mode=offline" in command


def test_cpu_rejects_mixed_precision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CPU training requires"):
        _config(
            tmp_path,
            devices=DeviceSelection.parse("cpu"),
            precision="bf16",
        )


@pytest.mark.parametrize("devices", ["", "0,", "0,0", "-1", "all", "cuda"])
def test_invalid_device_specs_are_rejected(devices: str) -> None:
    with pytest.raises(ValueError):
        DeviceSelection.parse(devices)


@pytest.mark.parametrize(
    "repo_id",
    ["", "teleopit_v3", "local/", "/teleopit_v3", "local/subdir/teleopit_v3", " local/teleopit_v3"],
)
def test_invalid_dataset_repo_ids_are_rejected(tmp_path: Path, repo_id: str) -> None:
    with pytest.raises(ValueError, match="<owner>/<dataset>"):
        _config(tmp_path, dataset_repo_id=repo_id)


def test_dry_run_does_not_create_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "output"
    config = _config(tmp_path, output_dir=output, dry_run=True)

    result = cli.execute(config, python_executable="python-test")

    assert result is None
    assert not output.exists()
    stdout = capsys.readouterr().out
    assert "8 per device, 8 global" in stdout
    assert "python-test -m accelerate.commands.launch" in stdout


def test_failed_training_does_not_write_postprocessing_files(tmp_path: Path) -> None:
    config = _config(tmp_path)

    def fail(command: list[str], *, check: bool) -> None:
        raise subprocess.CalledProcessError(7, command)

    with pytest.raises(subprocess.CalledProcessError):
        cli.execute(config, runner=fail)

    assert not (config.output_dir / "teleopit_train_config.json").exists()
    assert not (config.checkpoint_dir / "policy_manifest.json").exists()


def test_success_writes_resolved_config_and_one_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    calls: list[tuple[Path, str, str]] = []

    def run(command: list[str], *, check: bool) -> SimpleNamespace:
        config.checkpoint_dir.mkdir(parents=True)
        return SimpleNamespace(returncode=0)

    class FakeManifest:
        def write(self, checkpoint: Path) -> Path:
            path = checkpoint / "policy_manifest.json"
            path.write_text("{}\n", encoding="utf-8")
            return path

    def create(checkpoint: Path, *, checkpoint_id: str, dataset_repo_id: str) -> FakeManifest:
        calls.append((checkpoint, checkpoint_id, dataset_repo_id))
        return FakeManifest()

    monkeypatch.setattr(cli.PolicyManifest, "create", create)

    manifest_path = cli.execute(config, runner=run)

    assert manifest_path == config.checkpoint_dir / "policy_manifest.json"
    assert calls == [
        (
            config.checkpoint_dir,
            "act_teleopit_v3_h50_10-step-10",
            "local/teleopit_v3",
        )
    ]
    document = json.loads(
        (config.output_dir / "teleopit_train_config.json").read_text(encoding="utf-8")
    )
    assert document["world_size"] == 1
    assert document["global_batch_size"] == 8


def test_checkpoint_upload_requires_wandb(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires --logger=wandb"):
        _config(tmp_path, logger="swanlab", log_checkpoints=True)
