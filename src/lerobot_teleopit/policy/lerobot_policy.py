"""Shared LeRobot checkpoint runtime selected by a small policy adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lerobot_teleopit.policy.adapter import PolicyAdapter, get_adapter_class
from lerobot_teleopit.policy.base import ActionChunk, Observation, PolicyDescription, PolicyError
from lerobot_teleopit.policy.manifest import PolicyManifest


class LeRobotPolicy:
    """Load a supported LeRobot checkpoint behind the Teleopit policy interface."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cuda",
        act_temporal_ensemble_coeff: float | None = 0.01,
    ) -> None:
        self._checkpoint = Path(checkpoint).expanduser().resolve()
        self.manifest = PolicyManifest.load(self._checkpoint)
        torch, config, policy_class, make_pre_post_processors = _load_runtime_config(
            self._checkpoint,
            device,
        )
        if config.type != self.manifest.policy_type:
            raise ValueError(
                f"Checkpoint policy type {config.type!r} != manifest {self.manifest.policy_type!r}"
            )
        adapter_class = get_adapter_class(config.type)
        adapter_kwargs: dict[str, object] = {}
        if config.type == "act":
            adapter_kwargs["temporal_ensemble_coeff"] = act_temporal_ensemble_coeff
        self._adapter: PolicyAdapter = adapter_class(config, self.manifest, **adapter_kwargs)
        self._adapter.validate_config()

        policy = policy_class.from_pretrained(
            self._checkpoint,
            config=config,
            local_files_only=True,
            strict=True,
        )
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(self._checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        self._torch = torch
        self._config = config
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._device = device

    def describe(self) -> PolicyDescription:
        return PolicyDescription(
            policy_type=self.manifest.policy_type,
            policy_id=self.manifest.checkpoint_id,
            dataset_fps=self.manifest.dataset_fps,
            max_action_horizon=self.manifest.chunk_size,
        )

    def reset(self, session_id: str, task: str) -> None:
        del session_id, task
        self._adapter.reset(self._policy)

    def get_action(self, observation: Observation) -> ActionChunk:
        batch = self._adapter.build_batch(observation, self._torch)
        processed = self._preprocessor(batch)
        device_type = self._torch.device(self._device).type
        with (
            self._torch.inference_mode(),
            self._torch.autocast(
                device_type=device_type,
                enabled=bool(self._config.use_amp),
            ),
        ):
            normalized = self._policy.predict_action_chunk(processed)
        physical = self._postprocessor(normalized)
        if not isinstance(physical, self._torch.Tensor):
            raise PolicyError(
                f"{self.manifest.policy_type} postprocessor returned "
                f"{type(physical).__name__}, expected Tensor"
            )
        actions = physical.detach().cpu().numpy()
        return ActionChunk(actions=self._adapter.adapt_actions(actions, observation))


def _load_runtime_config(
    checkpoint: Path,
    device: str,
) -> tuple[Any, Any, type[Any], Any]:
    try:
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot policy serving requires the policy dependencies; install the matching extras"
        ) from exc
    parsed_device = torch.device(device)
    if parsed_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"LeRobot device {device!r} was requested but CUDA is unavailable; "
            "do not silently fall back to CPU"
        )
    if parsed_device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported LeRobot device: {device!r}")
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = device
    adapter_class = get_adapter_class(config.type)
    if adapter_class.policy_type != config.type:
        raise AssertionError("Policy adapter registry returned the wrong type")
    return torch, config, get_policy_class(config.type), make_pre_post_processors
