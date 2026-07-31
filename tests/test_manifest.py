from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lerobot_teleopit.policy.adapter import decode_jpeg
from lerobot_teleopit.policy.base import PolicyError
from lerobot_teleopit.policy.manifest import PolicyManifest


def _write_checkpoint(
    root: Path,
    *,
    chunk_size: int = 50,
    policy_type: str = "act",
) -> None:
    root.mkdir()
    config = {
        "type": policy_type,
        "input_features": {
            "observation.images.d435i_rgb": {
                "type": "VISUAL",
                "shape": [3, 480, 640],
            },
            "observation.state": {"type": "STATE", "shape": [43]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [52]}},
        "chunk_size": chunk_size,
        "n_action_steps": 3,
    }
    if policy_type == "groot":
        config.update(
            {
                "base_model_path": "nvidia/GR00T-N1.7-3B",
                "max_state_dim": 132,
                "max_action_dim": 132,
            }
        )
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "model.safetensors").touch()
    pre_state = "policy_preprocessor_step_4_normalizer_processor.safetensors"
    post_state = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    (root / pre_state).touch()
    (root / post_state).touch()
    if policy_type == "act":
        preprocessor = {
            "steps": [
                {"registry_name": "rename_observations_processor", "config": {}},
                {"registry_name": "to_batch_processor", "config": {}},
                {"registry_name": "device_processor", "config": {}},
                {
                    "registry_name": "teleopit_planar_relative_xy_absolute_z_rot6d_v1",
                    "config": {
                        "representation": "planar-relative-xy-absolute-z-relative-rot6d-v1",
                    },
                },
                {
                    "registry_name": "normalizer_processor",
                    "config": {},
                    "state_file": pre_state,
                },
            ]
        }
        postprocessor = {
            "steps": [
                {
                    "registry_name": "unnormalizer_processor",
                    "config": {},
                    "state_file": post_state,
                },
                {"registry_name": "device_processor", "config": {}},
            ]
        }
    else:
        preprocessor = {
            "steps": [
                {"registry_name": "rename_observations_processor", "config": {}},
                {"registry_name": "to_batch_processor", "config": {}},
                {
                    "registry_name": "teleopit_planar_relative_xy_absolute_z_rot6d_v1",
                    "config": {
                        "representation": "planar-relative-xy-absolute-z-relative-rot6d-v1",
                    },
                },
                {"registry_name": "groot_n1_7_pack_inputs_v1", "config": {}},
                {"registry_name": "groot_n1_7_vlm_encode_v1", "config": {}},
                {"registry_name": "device_processor", "config": {}},
            ]
        }
        postprocessor = {
            "steps": [
                {"registry_name": "groot_action_unpack_unnormalize_v2", "config": {}},
                {"registry_name": "device_processor", "config": {}},
            ]
        }
    (root / "policy_preprocessor.json").write_text(json.dumps(preprocessor), encoding="utf-8")
    (root / "policy_postprocessor.json").write_text(json.dumps(postprocessor), encoding="utf-8")


def test_manifest_creation_and_strict_reload(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint)
    manifest = PolicyManifest.create(
        checkpoint,
        checkpoint_id="act-pick-and-place-h50-step-100",
        dataset_repo_id="local/pick_and_place_cup",
    )
    manifest.write(checkpoint)
    loaded = PolicyManifest.load(checkpoint)

    assert loaded.chunk_size == 50
    assert loaded.n_action_steps == 3
    assert loaded.action_schema == "teleopit-g1-reference"
    assert loaded.action_dim == 50
    assert (
        loaded.root_pose_representation
        == "planar-relative-xy-absolute-z-relative-rot6d-v1"
    )
    assert loaded.policy_type == "act"
    assert set(loaded.to_dict()) == {
        "format",
        "observation_schema",
        "observation_dim",
        "action_schema",
        "action_dim",
        "root_pose_representation",
        "dataset_repo_id",
        "dataset_fps",
        "chunk_size",
        "n_action_steps",
        "policy_type",
        "checkpoint_id",
        "lerobot_version",
    }


def test_manifest_rejects_extra_fields(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint)
    document = PolicyManifest.create(
        checkpoint,
        checkpoint_id="act-test",
        dataset_repo_id="local/teleopit_v3",
    ).to_dict()
    document["unexpected"] = True
    (checkpoint / "policy_manifest.json").write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="fields mismatch"):
        PolicyManifest.load(checkpoint)


def test_manifest_signature_mismatch_fails_before_model_load(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint)
    manifest = PolicyManifest.create(
        checkpoint,
        checkpoint_id="act-pick-and-place-h50",
        dataset_repo_id="local/pick_and_place_cup",
    )
    document = manifest.to_dict()
    document["action_dim"] = 49
    (checkpoint / "policy_manifest.json").write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="action_dim mismatch"):
        PolicyManifest.load(checkpoint)


def test_manifest_rejects_previous_relative_z_representation(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint)
    manifest = PolicyManifest.create(
        checkpoint,
        checkpoint_id="act-old-relative-z",
        dataset_repo_id="local/pick_and_place_cup",
    )
    document = manifest.to_dict()
    document["root_pose_representation"] = "source-reference-delta-se3-rot6d-v1"
    (checkpoint / "policy_manifest.json").write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="root_pose_representation mismatch"):
        PolicyManifest.load(checkpoint)


def test_manifest_rejects_legacy_50d_model_output(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint)
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["output_features"]["action"]["shape"] = [50]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="output_features"):
        PolicyManifest.create(
            checkpoint,
            checkpoint_id="legacy-quaternion-output",
            dataset_repo_id="local/teleopit_v4",
        )


def test_groot_n17_manifest_creation_and_reload(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint, chunk_size=40, policy_type="groot")

    manifest = PolicyManifest.create(
        checkpoint,
        checkpoint_id="groot-n17-teleopit-step-10",
        dataset_repo_id="local/teleopit_v3",
    )
    manifest.write(checkpoint)

    loaded = PolicyManifest.load(checkpoint)
    assert loaded.policy_type == "groot"
    assert loaded.chunk_size == 40


def test_groot_n15_manifest_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint, chunk_size=40, policy_type="groot")
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["base_model_path"] = "nvidia/GR00T-N1.5-3B"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="N1.5"):
        PolicyManifest.create(
            checkpoint,
            checkpoint_id="legacy-groot",
            dataset_repo_id="local/teleopit_v3",
        )


def test_groot_manifest_rejects_horizon_beyond_n17_native_limit(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    _write_checkpoint(checkpoint, chunk_size=41, policy_type="groot")

    with pytest.raises(ValueError, match=r"chunk_size must be in \[1, 40\]"):
        PolicyManifest.create(
            checkpoint,
            checkpoint_id="groot-too-long",
            dataset_repo_id="local/teleopit_v3",
        )


def test_jpeg_decoder_requires_exact_camera_size(tmp_path: Path) -> None:
    path = tmp_path / "small.jpg"
    Image.fromarray(np.zeros((24, 32, 3), dtype=np.uint8)).save(path, format="JPEG")
    with pytest.raises(PolicyError, match="640x480"):
        decode_jpeg(path.read_bytes())
