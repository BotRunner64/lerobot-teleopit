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
        execution_horizon: int,
    ) -> None:
        self._checkpoint = Path(checkpoint).expanduser().resolve()
        self.manifest = PolicyManifest.load(self._checkpoint)
        if (
            not isinstance(execution_horizon, int)
            or isinstance(execution_horizon, bool)
            or not 1 <= execution_horizon <= self.manifest.chunk_size
        ):
            raise ValueError(
                "LeRobot execution_horizon must be an integer in "
                f"[1, {self.manifest.chunk_size}], got {execution_horizon!r}"
            )
        torch, config, policy_class, make_pre_post_processors = _load_runtime_config(
            self._checkpoint,
            device,
        )
        if config.type != self.manifest.policy_type:
            raise ValueError(
                f"Checkpoint policy type {config.type!r} != manifest {self.manifest.policy_type!r}"
            )
        adapter_class = get_adapter_class(config.type)
        self._adapter: PolicyAdapter = adapter_class(config, self.manifest)
        self._adapter.validate_config()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(self._checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        if config.type == "groot":
            effective_horizon = _groot_effective_execution_horizon(
                preprocessor,
                self.manifest.chunk_size,
            )
            if execution_horizon > effective_horizon:
                raise ValueError(
                    "LeRobot execution_horizon must not exceed the effective "
                    f"GR00T horizon {effective_horizon}, got {execution_horizon}"
                )
        # n_action_steps is not part of the learned ACT/GR00T weight shape. Keep
        # the serialized value covered by manifest validation above, then apply
        # the explicit deployment horizon before model creation.
        config.n_action_steps = execution_horizon

        policy = policy_class.from_pretrained(
            self._checkpoint,
            config=config,
            local_files_only=True,
            strict=True,
        )
        self._torch = torch
        self._config = config
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._device = device
        self._execution_horizon = execution_horizon

    def describe(self) -> PolicyDescription:
        return PolicyDescription(
            policy_type=self.manifest.policy_type,
            policy_id=self.manifest.checkpoint_id,
            dataset_fps=self.manifest.dataset_fps,
            max_action_horizon=self._execution_horizon,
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
        canonical = self._adapter.adapt_actions(actions, observation)
        return ActionChunk(
            actions=canonical[: self._execution_horizon].copy(),
        )


def _groot_effective_execution_horizon(
    preprocessor: Any,
    chunk_size: int,
) -> int:
    pack_steps = [
        step
        for step in preprocessor.steps
        if hasattr(step, "action_horizon") and hasattr(step, "valid_action_horizon")
    ]
    if len(pack_steps) != 1:
        raise ValueError("GR00T preprocessor must contain exactly one action-horizon packing step")
    pack_step = pack_steps[0]
    horizons = [chunk_size]
    for name in ("action_horizon", "valid_action_horizon"):
        value = getattr(pack_step, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"GR00T preprocessor {name} must be a positive integer, got {value!r}")
        horizons.append(value)
    return min(horizons)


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
