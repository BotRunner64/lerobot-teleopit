from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from lerobot_teleopit.training import launcher
from lerobot_teleopit.training.config import DeviceSelection, TrainConfig
from lerobot_teleopit.training.profiles import get_training_profile
from scripts import train_policy as train_script

WORKER_SCRIPT = "worker-test.py"


def _dataset(root: Path) -> Path:
    dataset = root / "teleopit_v3"
    meta = dataset / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text("{}\n", encoding="utf-8")
    return dataset


def _config(
    tmp_path: Path,
    *,
    policy_type: str = "act",
    **overrides: object,
) -> TrainConfig:
    profile = get_training_profile(policy_type)
    values: dict[str, object] = {
        "policy_type": policy_type,
        "policy_options": profile.resolve_policy_options(()),
        "dataset_root": _dataset(tmp_path),
        "dataset_repo_id": "local/teleopit_v3",
        "output_dir": tmp_path / "output",
        "run_name": f"{policy_type}_teleopit_v3_h{profile.default_chunk_size}_10",
        "steps": 10,
        "chunk_size": profile.default_chunk_size,
        "action_steps": profile.default_action_steps,
        "batch_size_per_device": profile.default_batch_size,
        "gradient_accumulation_steps": profile.default_gradient_accumulation_steps,
        "workers_per_device": profile.default_workers,
        "save_every": 5,
        "seed": 1000,
        "devices": DeviceSelection.parse("0"),
        "precision": "no",
        "logger": "none",
        "logger_mode": "online",
        "project": profile.default_project,
        "log_checkpoints": False,
        "dry_run": False,
    }
    values.update(overrides)
    return TrainConfig(**values)  # type: ignore[arg-type]


def test_act_named_arguments_resolve_profile_defaults(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    args = train_script.build_parser().parse_args(
        [
            "--policy",
            "act",
            "--dataset-root",
            str(dataset),
            "--devices",
            "0,2",
            "--steps",
            "20",
        ]
    )

    config = train_script.config_from_args(args, cwd=tmp_path)

    assert config.dataset_repo_id == "local/teleopit_v3"
    assert config.run_name == "act_teleopit_v3_h50_20"
    assert config.chunk_size == 50
    assert config.action_steps == 3
    assert config.devices.gpu_ids == (0, 2)
    assert config.world_size == 2
    assert config.global_batch_size == 64


def test_groot_resolves_short_command_to_n17_defaults(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    args = train_script.build_parser().parse_args(
        [
            "--policy",
            "groot",
            "--dataset-root",
            str(dataset),
            "--devices",
            "0,1,2,3",
            "--steps",
            "10",
        ]
    )

    config = train_script.config_from_args(args, cwd=tmp_path)
    command = launcher.build_launch_command(
        config,
        worker_script=WORKER_SCRIPT,
        python_executable="python-test",
    )

    assert config.run_name == "groot_teleopit_v3_h40_10"
    assert config.batch_size_per_device == 1
    assert config.gradient_accumulation_steps == 8
    assert config.devices.gpu_ids == (0, 1, 2, 3)
    assert config.loader_batch_size_per_device == 8
    assert config.global_batch_size == 32
    assert config.chunk_size == config.action_steps == 40
    assert "--policy.type=groot" in command
    assert "--policy.base_model_path=nvidia/GR00T-N1.7-3B" in command
    assert "--policy.embodiment_tag=new_embodiment" in command
    assert "--policy.use_bf16=true" in command
    assert "--policy.optimizer_lr=0.0001" in command
    assert "--policy.optimizer_weight_decay=0.00001" in command
    assert "--policy.warmup_ratio=0.05" in command
    assert "--policy.max_steps=10" in command
    assert "--batch_size=8" in command
    assert "--teleopit-micro-batch-size=1" in command
    assert "--teleopit-gradient-accumulation-steps=8" in command
    assert "--eval_steps=0" in command
    assert "--dataset.eval_split=0.0" in command


@pytest.mark.parametrize(
    ("devices", "world_size", "global_batch_size"),
    [
        ("0,1,2,3", 4, 32),
        ("0,1,2,3,4,5,6,7", 8, 64),
    ],
)
def test_groot_production_defaults_scale_with_runtime_world_size(
    tmp_path: Path,
    devices: str,
    world_size: int,
    global_batch_size: int,
) -> None:
    dataset = _dataset(tmp_path)
    args = train_script.build_parser().parse_args(
        ["--policy", "groot", "--dataset-root", str(dataset), "--devices", devices]
    )

    config = train_script.config_from_args(args, cwd=tmp_path)
    command = launcher.build_launch_command(
        config,
        worker_script=WORKER_SCRIPT,
        python_executable="python-test",
    )

    assert config.steps == 20_000
    assert config.world_size == world_size
    assert config.batch_size_per_device == 1
    assert config.gradient_accumulation_steps == 8
    assert config.global_batch_size == global_batch_size
    assert config.save_every == 1_000
    assert f"--num_processes={world_size}" in command
    assert "--multi_gpu" in command
    assert f"--gpu_ids={devices}" in command
    assert "--batch_size=8" in command
    assert "--steps=20000" in command
    assert "--policy.max_steps=20000" in command
    assert "--save_freq=1000" in command


def test_policy_arg_overrides_profile_without_duplicating_cli_options(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    args = train_script.build_parser().parse_args(
        [
            "--policy",
            "groot",
            "--dataset-root",
            str(dataset),
            "--devices",
            "0",
            "--policy-arg",
            "base_model_path=/models/groot-n17",
            "--policy-arg",
            "tune_top_llm_layers=2",
        ]
    )

    config = train_script.config_from_args(args, cwd=tmp_path)
    command = launcher.build_launch_command(
        config,
        worker_script=WORKER_SCRIPT,
        python_executable="python-test",
    )

    assert "--policy.base_model_path=/models/groot-n17" in command
    assert "--policy.tune_top_llm_layers=2" in command
    assert "--policy.base_model_path=nvidia/GR00T-N1.7-3B" not in command


def test_reserved_or_duplicate_policy_args_are_rejected() -> None:
    with pytest.raises(ValueError, match="managed"):
        launcher.parse_policy_overrides(["chunk_size=10"])
    with pytest.raises(ValueError, match="managed"):
        launcher.parse_policy_overrides(["max_steps=20"])
    with pytest.raises(ValueError, match="Duplicate"):
        launcher.parse_policy_overrides(["tune_llm=true", "tune_llm=false"])


def test_act_backbone_can_be_overridden_with_policy_arg(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    args = train_script.build_parser().parse_args(
        [
            "--policy",
            "act",
            "--dataset-root",
            str(dataset),
            "--devices",
            "0",
            "--policy-arg",
            "vision_backbone=resnet34",
        ]
    )

    config = train_script.config_from_args(args, cwd=tmp_path)

    assert dict(config.policy_options)["vision_backbone"] == "resnet34"


def test_groot_rejects_horizon_beyond_n17_native_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\[1, 40\].*GR00T N1.7"):
        _config(tmp_path, policy_type="groot", chunk_size=41, action_steps=40)


def test_multi_gpu_command_uses_one_process_per_explicit_device(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        devices=DeviceSelection.parse("1,3"),
        logger="swanlab",
        logger_mode="online",
    )

    command = launcher.build_launch_command(
        config,
        worker_script=WORKER_SCRIPT,
        python_executable="python-test",
    )

    assert command[:3] == ["python-test", "-m", "accelerate.commands.launch"]
    assert WORKER_SCRIPT in command
    assert "lerobot_teleopit.training.worker" not in command
    assert "--num_processes=2" in command
    assert "--multi_gpu" in command
    assert "--gpu_ids=1,3" in command
    assert "--batch_size=32" in command
    assert "--wandb.enable=true" in command
    assert "--wandb.mode=offline" in command
    assert "--wandb.add_tags=false" in command


@pytest.mark.parametrize("logger", ["swanlab", "both"])
def test_swanlab_compatibility_disables_lerobot_tags(
    tmp_path: Path, logger: str
) -> None:
    config = _config(tmp_path, logger=logger)

    command = launcher.build_launch_command(
        config,
        worker_script=WORKER_SCRIPT,
        python_executable="python-test",
    )

    assert "--wandb.add_tags=false" in command


def test_native_wandb_keeps_lerobot_tags(tmp_path: Path) -> None:
    config = _config(tmp_path, logger="wandb")

    command = launcher.build_launch_command(
        config,
        worker_script=WORKER_SCRIPT,
        python_executable="python-test",
    )

    assert "--wandb.add_tags=false" not in command


def test_cpu_rejects_mixed_precision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CPU training requires"):
        _config(
            tmp_path,
            devices=DeviceSelection.parse("cpu"),
            precision="bf16",
        )


def test_gradient_accumulation_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="gradient-accumulation-steps"):
        _config(tmp_path, gradient_accumulation_steps=0)


def test_device_selection_is_required_for_each_launch(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    with pytest.raises(SystemExit):
        train_script.build_parser().parse_args(
            ["--policy", "groot", "--dataset-root", str(dataset)]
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

    result = train_script.run(config, python_executable="python-test")

    assert result is None
    assert not output.exists()
    stdout = capsys.readouterr().out
    assert "Training ACT policy" in stdout
    assert "micro 32 per device x accumulation 1 x world 1 = 32 effective" in stdout
    assert "python-test -m accelerate.commands.launch" in stdout


def test_failed_training_does_not_write_postprocessing_files(tmp_path: Path) -> None:
    config = _config(tmp_path)

    def fail(command: list[str], *, check: bool) -> None:
        raise subprocess.CalledProcessError(7, command)

    with pytest.raises(subprocess.CalledProcessError):
        launcher.execute(config, worker_script=WORKER_SCRIPT, runner=fail)

    assert not (config.output_dir / "teleopit_train_config.json").exists()
    assert not (config.checkpoint_dir / "policy_manifest.json").exists()


def test_success_writes_resolved_config_and_one_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, policy_type="groot")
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

    monkeypatch.setattr(launcher.PolicyManifest, "create", create)

    manifest_path = launcher.execute(
        config,
        worker_script=WORKER_SCRIPT,
        runner=run,
    )

    assert manifest_path == config.checkpoint_dir / "policy_manifest.json"
    assert calls == [
        (
            config.checkpoint_dir,
            "groot_teleopit_v3_h40_10-step-10",
            "local/teleopit_v3",
        )
    ]
    document = json.loads(
        (config.output_dir / "teleopit_train_config.json").read_text(encoding="utf-8")
    )
    assert document["policy_type"] == "groot"
    assert document["policy_options"]["base_model_path"] == "nvidia/GR00T-N1.7-3B"
    assert document["world_size"] == 1
    assert document["gradient_accumulation_steps"] == 8
    assert document["loader_batch_size_per_device"] == 8
    assert document["global_batch_size"] == 8


def test_checkpoint_upload_requires_wandb(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires --logger=wandb"):
        _config(tmp_path, logger="swanlab", log_checkpoints=True)
