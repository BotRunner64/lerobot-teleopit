from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from lerobot_teleopit.data.action_codec import reference_actions_to_model_actions
from lerobot_teleopit.policy.planar_root_processor import (
    PlanarRelativeRootProcessorStep,
    planar_relative_root_actions,
)
from lerobot_teleopit.training.gradient_accumulation import (
    MicrobatchingPreprocessor,
    install_gradient_accumulation,
)
from lerobot_teleopit.training.planar_root import (
    compute_planar_root_action_stats,
    install_planar_root_training,
)


def _actions(root_x: list[float], root_z: list[float] | None = None) -> np.ndarray:
    actions = np.zeros((len(root_x), 50), dtype=np.float32)
    actions[:, 0] = root_x
    actions[:, 2] = 0.8 if root_z is None else root_z
    actions[:, 3] = 1.0
    actions[:, 7] = np.arange(len(root_x), dtype=np.float32)
    actions[:, 36:48] = 0.5
    return actions


def test_torch_processor_uses_chunk_source_xy_and_keeps_absolute_height() -> None:
    torch = pytest.importorskip("torch")
    action = torch.from_numpy(_actions([10.0, 11.0, 13.0]))

    relative = planar_relative_root_actions(action)

    assert tuple(relative.shape) == (3, 52)
    torch.testing.assert_close(relative[:, 0], torch.tensor([0.0, 1.0, 3.0]))
    torch.testing.assert_close(relative[:, 2], torch.tensor([0.8, 0.8, 0.8]))
    torch.testing.assert_close(
        relative[:, 3:9],
        torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * 3),
    )
    torch.testing.assert_close(relative[:, 9:], action[:, 7:])


def test_torch_and_numpy_rot6d_labels_match() -> None:
    torch = pytest.importorskip("torch")
    actions = _actions([1.0, 1.2, 1.5])
    quaternions = np.array(
        [[0.8, 0.1, 0.2, 0.3], [0.7, -0.2, 0.4, 0.1], [0.6, 0.3, -0.1, 0.5]],
        dtype=np.float32,
    )
    actions[:, 3:7] = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)

    torch_labels = planar_relative_root_actions(torch.from_numpy(actions))
    numpy_labels = reference_actions_to_model_actions(actions)

    torch.testing.assert_close(torch_labels, torch.from_numpy(numpy_labels))


def test_serialized_processor_is_an_inference_noop_without_action() -> None:
    step = PlanarRelativeRootProcessorStep()
    transition = {"observation": {"observation.state": object()}, "action": None}

    result = step(transition)  # type: ignore[arg-type]

    assert result is transition
    assert step.get_config() == {
        "representation": "planar-relative-xy-absolute-z-relative-rot6d-v1"
    }


def test_planar_root_statistics_exclude_episode_padding() -> None:
    pa = pytest.importorskip("pyarrow")
    first = _actions([10.0, 11.0, 13.0], [0.8, 0.9, 1.0])
    second = _actions([20.0, 24.0], [0.7, 0.75])
    actions = np.concatenate((first, second))
    table = pa.table(
        {
            "action": pa.array(
                actions.tolist(),
                type=pa.list_(pa.float32(), 50),
            ),
            "episode_index": pa.array([0, 0, 0, 1, 1], type=pa.int64()),
        }
    )
    reader = SimpleNamespace(
        hf_dataset=SimpleNamespace(data=table),
        delta_indices={"action": [0, 1, 2]},
    )
    dataset = SimpleNamespace(_ensure_reader=lambda: reader)

    stats = compute_planar_root_action_stats(dataset)

    # Valid labels are 3+2+1 for episode 0 and 2+1 for episode 1. Padded
    # end-of-episode targets are deliberately absent.
    assert int(stats["count"][0]) == 9
    assert stats["min"][0] == 0.0
    assert stats["max"][0] == 4.0
    assert stats["mean"][0] == pytest.approx(10.0 / 9.0)
    assert stats["mean"][2] == pytest.approx(7.8 / 9.0)
    assert stats["min"][2] == pytest.approx(0.7)
    assert stats["max"][2] == pytest.approx(1.0)
    assert stats["mean"][3] == 1.0
    assert stats["std"][3] == 0.0
    assert stats["mean"][7] == 1.0
    assert stats["std"][7] == 0.0
    assert stats["mean"].shape == (52,)


def test_training_dataset_metadata_exposes_52d_model_actions() -> None:
    pa = pytest.importorskip("pyarrow")
    actions = _actions([10.0, 11.0])
    table = pa.table(
        {
            "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), 50)),
            "episode_index": pa.array([0, 0], type=pa.int64()),
        }
    )
    reader = SimpleNamespace(
        hf_dataset=SimpleNamespace(data=table),
        delta_indices={"action": [0, 1]},
    )
    features = {
        "action": {
            "dtype": "float32",
            "shape": [50],
            "names": [f"action_{index}" for index in range(50)],
        }
    }
    class FakeMeta:
        def __init__(self) -> None:
            self.stats: dict[str, object] = {}
            self.info = SimpleNamespace(features=features)

        @property
        def features(self) -> dict[str, dict[str, object]]:
            return self.info.features

    meta = FakeMeta()
    dataset = SimpleNamespace(meta=meta, reader=reader, _ensure_reader=lambda: reader)
    train_module = SimpleNamespace(
        make_train_eval_datasets=lambda cfg: (dataset, None),
        make_pre_post_processors=lambda *args, **kwargs: (object(), object()),
    )

    install_planar_root_training(train_module)
    installed, _ = train_module.make_train_eval_datasets(object())

    assert installed.meta.features["action"]["shape"] == [52]
    assert len(installed.meta.features["action"]["names"]) == 52
    assert installed.meta.features["action"]["names"][:3] == [
        "root_delta.source_x",
        "root_delta.source_y",
        "root_pos.absolute_z",
    ]
    assert installed.meta.stats["action"]["mean"].shape == (52,)


def test_processor_is_inserted_inside_gradient_accumulation_wrapper() -> None:
    normalizer_type = type(
        "FakeNormalizer",
        (),
        {"_registry_name": "normalizer_processor"},
    )
    pipeline = SimpleNamespace(steps=[normalizer_type()])
    train_module = SimpleNamespace(
        make_train_eval_datasets=lambda cfg: (cfg, None),
        make_pre_post_processors=lambda *args, **kwargs: (pipeline, object()),
        update_policy=object(),
    )

    install_planar_root_training(train_module)
    install_gradient_accumulation(
        train_module,
        micro_batch_size=1,
        gradient_accumulation_steps=2,
    )
    preprocessor, _ = train_module.make_pre_post_processors()

    assert isinstance(preprocessor, MicrobatchingPreprocessor)
    names = [
        getattr(step.__class__, "_registry_name", None)
        for step in preprocessor._preprocessor.steps
    ]
    assert names == [
        "teleopit_planar_relative_xy_absolute_z_rot6d_v1",
        "normalizer_processor",
    ]
