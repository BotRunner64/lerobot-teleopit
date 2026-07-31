from __future__ import annotations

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


def _observation(
    tmp_path,
    *,
    timestamp: int = 1,
    source_reference_root_pose: np.ndarray | None = None,
) -> Observation:
    image_path = tmp_path / "frame.jpg"
    Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8)).save(image_path, format="JPEG")
    state = np.zeros(43, dtype=np.float32)
    state[29:41] = 0.5
    anchor = (
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if source_reference_root_pose is None
        else np.asarray(source_reference_root_pose, dtype=np.float32)
    )
    return Observation(
        session_id="session",
        sequence_id=1,
        onboard_monotonic_timestamp_ns=timestamp,
        task="pick up the cup",
        jpeg_image=image_path.read_bytes(),
        state=state,
        source_reference_root_pose=anchor,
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


def _model_actions(horizon: int) -> np.ndarray:
    actions = np.zeros((1, horizon, 52), dtype=np.float32)
    actions[:, :, 3] = 1.0
    actions[:, :, 7] = 1.0
    actions[:, :, 38:50] = 0.5
    return actions


def test_registry_is_explicit_and_rejects_unknown_policy() -> None:
    assert supported_policy_types() == ("act", "groot")
    assert get_adapter_class("groot") is GrootAdapter
    with pytest.raises(ValueError, match="Unsupported LeRobot policy"):
        get_adapter_class("diffusion")


def test_act_adapter_projects_hand_and_reconstructs_reference_actions(tmp_path) -> None:
    manifest = SimpleNamespace(chunk_size=50, n_action_steps=3, dataset_fps=30)
    adapter = ActAdapter(_act_config(), manifest)
    actions = _model_actions(50)
    actions[:, :, 3] = 2.0
    actions[0, 0, 38] = -0.2

    canonical = adapter.adapt_actions(actions, _observation(tmp_path))

    assert canonical.shape == (50, 50)
    assert canonical[0, 36] == 0.0
    np.testing.assert_allclose(canonical[:, 3:7], np.tile([1, 0, 0, 0], (50, 1)))


def test_adapter_uses_source_frame_for_xy_and_keeps_absolute_height(tmp_path) -> None:
    adapter = GrootAdapter(_config(), _manifest())
    actions = _model_actions(40)
    actions[0, 0, 2] = 0.85
    actions[0, 1, :3] = [1.0, 0.0, 0.9]
    actions[0, 2, :3] = [2.0, 0.0, 1.0]
    half_sqrt = np.float32(np.sqrt(0.5))
    anchor = np.array(
        [10.0, -3.0, 0.8, half_sqrt, 0.0, 0.0, half_sqrt],
        dtype=np.float32,
    )

    canonical = adapter.adapt_actions(
        actions,
        _observation(tmp_path, source_reference_root_pose=anchor),
    )

    np.testing.assert_allclose(
        canonical[0, :7],
        [10.0, -3.0, 0.85, *anchor[3:7]],
        atol=1e-6,
    )
    np.testing.assert_allclose(canonical[1, :3], [10.0, -2.0, 0.9], atol=1e-6)
    np.testing.assert_allclose(canonical[2, :3], [10.0, -1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(canonical[:3, 3:7], np.tile(anchor[3:7], (3, 1)))


def test_groot_batch_preserves_language_and_43d_policy_state(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    adapter = GrootAdapter(_config(), _manifest())

    batch = adapter.build_batch(_observation(tmp_path), torch)

    assert batch["task"] == "pick up the cup"
    assert tuple(batch["observation.images.d435i_rgb"].shape) == (3, 480, 640)
    assert tuple(batch["observation.state"].shape) == (43,)


def test_shared_batch_rejects_noncanonical_hand_state(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    adapter = GrootAdapter(_config(), _manifest())
    observation = _observation(tmp_path)
    observation.state[29] = 1.1

    with pytest.raises(PolicyError, match="closure values"):
        adapter.build_batch(observation, torch)


def test_groot_output_is_strict_about_hand_domain(tmp_path) -> None:
    adapter = GrootAdapter(_config(), _manifest())
    actions = _model_actions(40)
    observation = _observation(tmp_path)

    assert adapter.adapt_actions(actions, observation).shape == (40, 50)
    actions[0, 0, 38] = -0.1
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
            return torch.from_numpy(_model_actions(self.horizon))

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
            return torch.from_numpy(_model_actions(16))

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


def test_shared_runtime_act_returns_full_trained_chunk_without_action_step_override(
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
            actions = _model_actions(50)
            actions[0, :, 2] = np.arange(50, dtype=np.float32)
            return torch.from_numpy(actions)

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
    assert chunk.actions[0, 2] == 0.0
    assert chunk.actions[-1, 2] == 49.0
