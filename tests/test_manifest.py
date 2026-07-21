from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lerobot_teleopit.policy.base import PolicyError
from lerobot_teleopit.policy.lerobot_policy import _decode_jpeg, _project_canonical_actions
from lerobot_teleopit.policy.manifest import PolicyManifest


def _write_checkpoint(root: Path, *, chunk_size: int = 50) -> None:
    root.mkdir()
    config = {
        "type": "act",
        "input_features": {
            "observation.images.d435i_rgb": {
                "type": "VISUAL",
                "shape": [3, 480, 640],
            },
            "observation.state": {"type": "STATE", "shape": [68]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [50]}},
        "chunk_size": chunk_size,
        "n_action_steps": 3,
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "model.safetensors").touch()
    pre_state = "policy_preprocessor_step_3_normalizer_processor.safetensors"
    post_state = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    (root / pre_state).touch()
    (root / post_state).touch()
    preprocessor = {
        "steps": [
            {"registry_name": "rename_observations_processor", "config": {}},
            {"registry_name": "to_batch_processor", "config": {}},
            {"registry_name": "device_processor", "config": {}},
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
    assert loaded.policy_type == "act"
    assert set(loaded.to_dict()) == {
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


def test_jpeg_decoder_requires_exact_camera_size(tmp_path: Path) -> None:
    path = tmp_path / "small.jpg"
    Image.fromarray(np.zeros((24, 32, 3), dtype=np.uint8)).save(path, format="JPEG")
    with pytest.raises(PolicyError, match="640x480"):
        _decode_jpeg(path.read_bytes())


def test_act_projection_bounds_only_hand_and_normalizes_quaternion() -> None:
    actions = np.zeros((2, 50), dtype=np.float32)
    actions[:, 3] = 2.0
    actions[:, 36:48] = 0.5
    actions[0, 36] = -0.2
    actions[1, 47] = 1.3
    actions[:, 48:50] = [[-12.0, 40.0], [20.0, -5.0]]

    projected = _project_canonical_actions(actions)

    assert projected[0, 36] == 0.0
    assert projected[1, 47] == 1.0
    np.testing.assert_allclose(projected[:, 3:7], [[1, 0, 0, 0], [1, 0, 0, 0]])
    np.testing.assert_array_equal(projected[:, 48:50], actions[:, 48:50])
