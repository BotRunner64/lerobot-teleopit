"""Shared LeRobot checkpoint runtime selected by a small policy adapter."""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

from lerobot_teleopit.policy.adapter import PolicyAdapter, get_adapter_class
from lerobot_teleopit.policy.base import ActionChunk, Observation, PolicyDescription, PolicyError
from lerobot_teleopit.policy.groot_rtc import GrootRTCController
from lerobot_teleopit.policy.manifest import PolicyManifest

LOGGER = logging.getLogger(__name__)


class LeRobotPolicy:
    """Load a supported LeRobot checkpoint behind the Teleopit policy interface."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cuda",
        act_temporal_ensemble_coeff: float | None = 0.01,
        groot_rtc_execution_horizon: int | None = None,
        groot_rtc_ramp_rate: float | None = None,
    ) -> None:
        _validate_groot_rtc_options(
            execution_horizon=groot_rtc_execution_horizon,
            ramp_rate=groot_rtc_ramp_rate,
        )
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
        rtc_requested = groot_rtc_execution_horizon is not None
        if config.type != "groot" and (
            rtc_requested or groot_rtc_ramp_rate is not None
        ):
            raise ValueError("GR00T RTC options require a GR00T checkpoint")
        if rtc_requested and bool(getattr(config, "use_relative_actions", False)):
            raise ValueError(
                "Teleopit GR00T RTC currently requires use_relative_actions=false; "
                "native relative-action prefixes need observation-state re-anchoring"
            )
        if groot_rtc_ramp_rate is not None:
            config.rtc_ramp_rate = float(groot_rtc_ramp_rate)
        adapter_class = get_adapter_class(config.type)
        adapter_kwargs: dict[str, object] = {}
        if config.type == "act":
            adapter_kwargs["temporal_ensemble_coeff"] = act_temporal_ensemble_coeff
        self._adapter: PolicyAdapter = adapter_class(config, self.manifest, **adapter_kwargs)
        self._adapter.validate_config()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(self._checkpoint),
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        if config.type == "groot":
            action_horizon = _groot_effective_action_horizon(
                preprocessor,
                self.manifest.chunk_size,
                self.manifest.n_action_steps,
            )
            config.n_action_steps = action_horizon
        else:
            action_horizon = self.manifest.chunk_size

        self._groot_rtc: GrootRTCController | None = None
        if rtc_requested:
            from lerobot.policies.rtc.configuration_rtc import RTCConfig

            config.rtc_config = RTCConfig(
                enabled=True,
                execution_horizon=groot_rtc_execution_horizon,
            )
            self._groot_rtc = GrootRTCController(
                torch,
                action_horizon=action_horizon,
                execution_horizon=groot_rtc_execution_horizon,
                action_fps=self.manifest.dataset_fps,
            )
            LOGGER.info(
                "GR00T RTC enabled: execution_horizon=%d action_horizon=%d "
                "action_fps=%d ramp_rate=%s",
                groot_rtc_execution_horizon,
                action_horizon,
                self.manifest.dataset_fps,
                (
                    "checkpoint-default"
                    if groot_rtc_ramp_rate is None
                    else f"{groot_rtc_ramp_rate:.6g}"
                ),
            )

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
        self._action_horizon = action_horizon

    def describe(self) -> PolicyDescription:
        return PolicyDescription(
            policy_type=self.manifest.policy_type,
            policy_id=self.manifest.checkpoint_id,
            dataset_fps=self.manifest.dataset_fps,
            max_action_horizon=self._action_horizon,
        )

    def reset(self, session_id: str, task: str) -> None:
        del session_id, task
        self._adapter.reset(self._policy)
        if self._groot_rtc is not None:
            self._groot_rtc.reset()

    def get_action(self, observation: Observation) -> ActionChunk:
        started = time.perf_counter()
        rtc_inputs = None
        if self._groot_rtc is not None:
            try:
                rtc_inputs = self._groot_rtc.prepare(
                    observation.onboard_monotonic_timestamp_ns
                )
            except ValueError as exc:
                raise PolicyError(f"GR00T RTC input preparation failed: {exc}") from exc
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
            if rtc_inputs is not None and rtc_inputs.prev_chunk_left_over is not None:
                normalized = self._policy.predict_action_chunk(
                    processed,
                    inference_delay=rtc_inputs.inference_delay,
                    prev_chunk_left_over=rtc_inputs.prev_chunk_left_over,
                )
            else:
                normalized = self._policy.predict_action_chunk(processed)
        rtc_actions = None
        if self._groot_rtc is not None:
            if not isinstance(normalized, self._torch.Tensor):
                raise PolicyError(
                    "GR00T RTC requires predict_action_chunk to return a Tensor, "
                    f"got {type(normalized).__name__}"
                )
            rtc_actions = normalized.detach().clone()
        physical = self._postprocessor(normalized)
        if not isinstance(physical, self._torch.Tensor):
            raise PolicyError(
                f"{self.manifest.policy_type} postprocessor returned "
                f"{type(physical).__name__}, expected Tensor"
            )
        actions = physical.detach().cpu().numpy()
        canonical = self._adapter.adapt_actions(actions, observation)
        if self._groot_rtc is not None:
            try:
                self._groot_rtc.commit(
                    rtc_actions,
                    source_timestamp_ns=observation.onboard_monotonic_timestamp_ns,
                    latency_s=time.perf_counter() - started,
                )
            except ValueError as exc:
                raise PolicyError(f"GR00T RTC state update failed: {exc}") from exc
            if rtc_inputs is not None:
                LOGGER.debug(
                    "GR00T RTC source_timestamp_ns=%d source_age_steps=%s "
                    "overlap_steps=%d estimated_delay_steps=%d "
                    "estimated_latency_ms=%.3f",
                    observation.onboard_monotonic_timestamp_ns,
                    (
                        "none"
                        if rtc_inputs.source_age_steps is None
                        else f"{rtc_inputs.source_age_steps:.3f}"
                    ),
                    rtc_inputs.overlap_steps,
                    rtc_inputs.inference_delay,
                    rtc_inputs.estimated_latency_ms,
                )
        return ActionChunk(actions=canonical.copy())


def _groot_effective_action_horizon(
    preprocessor: Any,
    chunk_size: int,
    n_action_steps: int,
) -> int:
    pack_steps = [
        step
        for step in preprocessor.steps
        if hasattr(step, "action_horizon") and hasattr(step, "valid_action_horizon")
    ]
    if len(pack_steps) != 1:
        raise ValueError("GR00T preprocessor must contain exactly one action-horizon packing step")
    pack_step = pack_steps[0]
    horizons = [chunk_size, n_action_steps]
    for name in ("action_horizon", "valid_action_horizon"):
        value = getattr(pack_step, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"GR00T preprocessor {name} must be a positive integer, got {value!r}")
        horizons.append(value)
    return min(horizons)


def _validate_groot_rtc_options(
    *,
    execution_horizon: object,
    ramp_rate: object,
) -> None:
    if execution_horizon is not None and (
        not isinstance(execution_horizon, int)
        or isinstance(execution_horizon, bool)
        or execution_horizon <= 0
    ):
        raise ValueError("GR00T RTC execution_horizon must be a positive integer")
    if ramp_rate is not None:
        if execution_horizon is None:
            raise ValueError("GR00T RTC ramp_rate requires execution_horizon")
        if (
            not isinstance(ramp_rate, (int, float))
            or isinstance(ramp_rate, bool)
            or not math.isfinite(float(ramp_rate))
            or float(ramp_rate) <= 0.0
        ):
            raise ValueError("GR00T RTC ramp_rate must be finite and > 0")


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
    return torch, config, get_policy_class(config.type), make_pre_post_processors
