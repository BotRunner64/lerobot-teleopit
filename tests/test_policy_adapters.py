from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import lerobot_teleopit.policy.lerobot_policy as runtime_module
from lerobot_teleopit.policy.act_adapter import ActAdapter
from lerobot_teleopit.policy.adapter import get_adapter_class, supported_policy_types
from lerobot_teleopit.policy.base import Observation, PolicyError
from lerobot_teleopit.policy.groot_adapter import GrootAdapter
from lerobot_teleopit.policy.lerobot_policy import LeRobotPolicy


def _config() -> SimpleNamespace:
    visual = SimpleNamespace(type=SimpleNamespace(value="VISUAL"))
    return SimpleNamespace(
        type="groot",
        chunk_size=40,
        n_action_steps=40,
        max_state_dim=132,
        max_action_dim=132,
        base_model_path="nvidia/GR00T-N1.7-3B",
        use_relative_actions=False,
        input_features={"observation.images.d435i_rgb": visual},
    )


def _manifest() -> SimpleNamespace:
    return SimpleNamespace(chunk_size=40, n_action_steps=40, dataset_fps=30)


def _act_config() -> SimpleNamespace:
    config = _config()
    config.type = "act"
    config.chunk_size = 50
    config.n_action_steps = 3
    return config


def _observation(tmp_path, *, timestamp: int = 1) -> Observation:
    image_path = tmp_path / "frame.jpg"
    Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8)).save(image_path, format="JPEG")
    state = np.zeros(68, dtype=np.float32)
    state[58] = 1.0
    return Observation(
        session_id="session",
        sequence_id=1,
        onboard_monotonic_timestamp_ns=timestamp,
        task="pick up the cup",
        jpeg_image=image_path.read_bytes(),
        state=state,
    )


class _FakeGrootPreprocessor:
    def __init__(self, *, action_horizon: int = 40, valid_action_horizon: int = 40) -> None:
        self.steps = (
            SimpleNamespace(
                action_horizon=action_horizon,
                valid_action_horizon=valid_action_horizon,
            ),
        )

    def __call__(self, batch):
        return batch


def test_registry_is_explicit_and_rejects_unknown_policy() -> None:
    assert supported_policy_types() == ("act", "groot")
    assert get_adapter_class("groot") is GrootAdapter
    with pytest.raises(ValueError, match="Unsupported LeRobot policy"):
        get_adapter_class("diffusion")


def test_act_adapter_preserves_projection_behavior(tmp_path) -> None:
    manifest = SimpleNamespace(chunk_size=50, n_action_steps=3, dataset_fps=30)
    adapter = ActAdapter(_act_config(), manifest, temporal_ensemble_coeff=None)
    actions = np.zeros((1, 50, 50), dtype=np.float32)
    actions[:, :, 3] = 2.0
    actions[:, :, 36:48] = 0.5
    actions[0, 0, 36] = -0.2

    canonical = adapter.adapt_actions(actions, _observation(tmp_path))

    assert canonical.shape == (50, 50)
    assert canonical[0, 36] == 0.0
    np.testing.assert_allclose(canonical[:, 3:7], np.tile([1, 0, 0, 0], (50, 1)))


def test_act_adapter_ensembles_timestamp_aligned_chunks_and_resets(tmp_path) -> None:
    manifest = SimpleNamespace(chunk_size=50, n_action_steps=3, dataset_fps=30)
    adapter = ActAdapter(_act_config(), manifest, temporal_ensemble_coeff=0.01)
    old = np.zeros((1, 50, 50), dtype=np.float32)
    old[:, :, 2] = 0.78
    old[:, :, 3] = 1.0
    old[:, :, 36:48] = 0.5
    new = old.copy()
    new[:, :, 7] = 1.0

    adapter.adapt_actions(old, _observation(tmp_path, timestamp=1_000_000_000))
    actual = adapter.adapt_actions(new, _observation(tmp_path, timestamp=1_100_000_000))

    new_weight = np.exp(-0.01) / (1.0 + np.exp(-0.01))
    np.testing.assert_allclose(actual[:47, 7], new_weight, rtol=0.0, atol=1e-7)
    np.testing.assert_array_equal(actual[47:, 7], np.ones(3, dtype=np.float32))

    class FakePolicy:
        def reset(self) -> None:
            pass

    adapter.reset(FakePolicy())
    reset_result = adapter.adapt_actions(
        new,
        _observation(tmp_path, timestamp=2_000_000_000),
    )
    np.testing.assert_array_equal(reset_result, new[0])


def test_groot_batch_preserves_language_task(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    adapter = GrootAdapter(_config(), _manifest())

    batch = adapter.build_batch(_observation(tmp_path), torch)

    assert batch["task"] == "pick up the cup"
    assert tuple(batch["observation.images.d435i_rgb"].shape) == (3, 480, 640)
    assert tuple(batch["observation.state"].shape) == (68,)


def test_shared_batch_canonicalizes_equivalent_state_quaternions(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    adapter = GrootAdapter(_config(), _manifest())
    positive = _observation(tmp_path)
    positive.state[58:62] = [0.5, -0.5, -0.5, -0.5]
    negative = replace(positive, state=positive.state.copy())
    negative.state[58:62] *= -1.0

    positive_batch = adapter.build_batch(positive, torch)
    negative_batch = adapter.build_batch(negative, torch)

    torch.testing.assert_close(
        positive_batch["observation.state"],
        negative_batch["observation.state"],
    )
    np.testing.assert_array_equal(positive.state[58:62], [0.5, -0.5, -0.5, -0.5])
    np.testing.assert_array_equal(negative.state[58:62], [-0.5, 0.5, 0.5, 0.5])


def test_groot_output_is_strict_about_hand_domain(tmp_path) -> None:
    adapter = GrootAdapter(_config(), _manifest())
    actions = np.zeros((1, 40, 50), dtype=np.float32)
    actions[:, :, 3] = 1.0
    actions[:, :, 36:48] = 0.5
    observation = _observation(tmp_path)

    assert adapter.adapt_actions(actions, observation).shape == (40, 50)
    actions[0, 0, 36] = -0.1
    with pytest.raises(PolicyError, match="invalid canonical"):
        adapter.adapt_actions(actions, observation)


def test_shared_runtime_selects_groot_and_preserves_task(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    config = _config()
    config.device = "cpu"
    config.use_amp = False
    manifest = _manifest()
    manifest.policy_type = "groot"
    manifest.checkpoint_id = "groot-test"
    observed: dict[str, object] = {}

    class FakePolicy:
        def __init__(self, horizon: int) -> None:
            self.horizon = horizon

        def reset(self) -> None:
            observed["reset"] = True

        def predict_action_chunk(self, batch):
            observed["task"] = batch["task"]
            actions = torch.zeros((1, self.horizon, 50), dtype=torch.float32)
            actions[:, :, 3] = 1.0
            actions[:, :, 36:48] = 0.5
            return actions

    class FakePolicyClass:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            observed["checkpoint"] = checkpoint
            observed["local_files_only"] = kwargs["local_files_only"]
            observed["runtime_n_action_steps"] = kwargs["config"].n_action_steps
            return FakePolicy(kwargs["config"].n_action_steps)

    def make_processors(**kwargs):
        observed["processor_type"] = kwargs["policy_cfg"].type
        return _FakeGrootPreprocessor(), (lambda actions: actions)

    monkeypatch.setattr(runtime_module.PolicyManifest, "load", lambda checkpoint: manifest)
    monkeypatch.setattr(
        runtime_module,
        "_load_runtime_config",
        lambda checkpoint, device: (torch, config, FakePolicyClass, make_processors),
    )

    runtime = LeRobotPolicy(tmp_path / "checkpoint", device="cpu")
    runtime.reset("session", "pick up the cup")
    chunk = runtime.get_action(_observation(tmp_path, timestamp=2))

    assert runtime.describe().policy_type == "groot"
    assert runtime.describe().max_action_horizon == 40
    assert chunk.actions.shape == (40, 50)
    assert observed == {
        "checkpoint": (tmp_path / "checkpoint").resolve(),
        "local_files_only": True,
        "processor_type": "groot",
        "runtime_n_action_steps": 40,
        "reset": True,
        "task": "pick up the cup",
    }


def test_shared_runtime_clamps_groot_horizon_to_processor_limit(
    tmp_path,
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    config = _config()
    config.device = "cpu"
    config.use_amp = False
    manifest = _manifest()
    manifest.policy_type = "groot"
    manifest.checkpoint_id = "groot-test"
    observed: dict[str, object] = {}

    class FakePolicy:
        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch):
            del batch
            actions = torch.zeros((1, 16, 50), dtype=torch.float32)
            actions[:, :, 3] = 1.0
            actions[:, :, 36:48] = 0.5
            return actions

    class FakePolicyClass:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            del checkpoint
            observed["runtime_n_action_steps"] = kwargs["config"].n_action_steps
            return FakePolicy()

    def make_processors(**kwargs):
        del kwargs
        return (
            _FakeGrootPreprocessor(action_horizon=40, valid_action_horizon=16),
            lambda actions: actions,
        )

    monkeypatch.setattr(runtime_module.PolicyManifest, "load", lambda checkpoint: manifest)
    monkeypatch.setattr(
        runtime_module,
        "_load_runtime_config",
        lambda checkpoint, device: (torch, config, FakePolicyClass, make_processors),
    )

    runtime = LeRobotPolicy(tmp_path / "checkpoint", device="cpu")
    chunk = runtime.get_action(_observation(tmp_path, timestamp=2))

    assert observed["runtime_n_action_steps"] == 16
    assert config.n_action_steps == 16
    assert runtime.describe().max_action_horizon == 16
    assert chunk.actions.shape == (16, 50)


def test_shared_runtime_supplies_timestamp_aligned_groot_rtc_prefix(
    tmp_path,
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    config = _config()
    config.device = "cpu"
    config.use_amp = False
    config.rtc_ramp_rate = None
    manifest = _manifest()
    manifest.policy_type = "groot"
    manifest.checkpoint_id = "groot-test"
    calls: list[dict[str, object]] = []
    reset_count = 0

    class FakePolicy:
        def reset(self) -> None:
            nonlocal reset_count
            reset_count += 1

        def predict_action_chunk(self, batch, **kwargs):
            del batch
            calls.append(kwargs)
            actions = torch.zeros((1, 40, 50), dtype=torch.float32)
            actions[0, :, 7] = torch.arange(40, dtype=torch.float32) / 100.0
            actions[:, :, 3] = 1.0
            actions[:, :, 36:48] = 0.5
            return actions

    class FakePolicyClass:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            del checkpoint
            assert kwargs["config"].rtc_config.execution_horizon == 4
            assert kwargs["config"].rtc_ramp_rate == pytest.approx(5.0)
            return FakePolicy()

    def make_processors(**kwargs):
        del kwargs
        return _FakeGrootPreprocessor(), (lambda actions: actions)

    clock = iter((10.0, 10.09, 20.0, 20.09, 30.0, 30.09))
    monkeypatch.setattr(runtime_module.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(runtime_module.PolicyManifest, "load", lambda checkpoint: manifest)
    monkeypatch.setattr(
        runtime_module,
        "_load_runtime_config",
        lambda checkpoint, device: (torch, config, FakePolicyClass, make_processors),
    )

    runtime = LeRobotPolicy(
        tmp_path / "checkpoint",
        device="cpu",
        groot_rtc_execution_horizon=4,
        groot_rtc_ramp_rate=5.0,
    )
    runtime.get_action(_observation(tmp_path, timestamp=1_000_000_000))
    runtime.get_action(_observation(tmp_path, timestamp=1_100_000_000))

    assert calls[0] == {}
    assert calls[1]["inference_delay"] == 3
    prefix = calls[1]["prev_chunk_left_over"]
    assert isinstance(prefix, torch.Tensor)
    assert tuple(prefix.shape) == (1, 4, 50)
    torch.testing.assert_close(
        prefix[0, :, 7],
        torch.tensor([0.03, 0.04, 0.05, 0.06]),
    )

    runtime.reset("session", "pick up the cup")
    runtime.get_action(_observation(tmp_path, timestamp=2_000_000_000))
    assert calls[2] == {}
    assert reset_count == 1


def test_shared_runtime_rejects_rtc_for_relative_groot(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    config = _config()
    config.type = "groot"
    config.use_relative_actions = True
    manifest = _manifest()
    manifest.policy_type = "groot"
    manifest.checkpoint_id = "groot-test"

    monkeypatch.setattr(runtime_module.PolicyManifest, "load", lambda checkpoint: manifest)
    monkeypatch.setattr(
        runtime_module,
        "_load_runtime_config",
        lambda checkpoint, device: (torch, config, object, object),
    )

    with pytest.raises(ValueError, match="requires use_relative_actions=false"):
        LeRobotPolicy(
            tmp_path / "checkpoint",
            device="cpu",
            groot_rtc_execution_horizon=4,
        )


def test_shared_runtime_act_returns_full_trained_chunk_without_overriding_action_steps(
    tmp_path,
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    config = _act_config()
    config.device = "cpu"
    config.use_amp = False
    manifest = SimpleNamespace(
        policy_type="act",
        checkpoint_id="act-test",
        chunk_size=50,
        n_action_steps=3,
        dataset_fps=30,
    )

    class FakePolicy:
        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch):
            del batch
            actions = torch.zeros((1, 50, 50), dtype=torch.float32)
            actions[0, :, 2] = torch.arange(50, dtype=torch.float32)
            actions[:, :, 3] = 1.0
            actions[:, :, 36:48] = 0.5
            return actions

    class FakePolicyClass:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            del checkpoint, kwargs
            return FakePolicy()

    def make_processors(**kwargs):
        del kwargs
        return (lambda batch: batch), (lambda actions: actions)

    monkeypatch.setattr(runtime_module.PolicyManifest, "load", lambda checkpoint: manifest)
    monkeypatch.setattr(
        runtime_module,
        "_load_runtime_config",
        lambda checkpoint, device: (torch, config, FakePolicyClass, make_processors),
    )

    runtime = LeRobotPolicy(tmp_path / "checkpoint", device="cpu")
    runtime.reset("session", "pick up the cup")
    chunk = runtime.get_action(_observation(tmp_path, timestamp=2))

    assert config.n_action_steps == 3
    assert runtime.describe().max_action_horizon == 50
    assert chunk.actions.shape == (50, 50)
    np.testing.assert_array_equal(chunk.actions[:, 2], np.arange(50, dtype=np.float32))
