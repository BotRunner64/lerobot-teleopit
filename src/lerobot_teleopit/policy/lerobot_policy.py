"""Thin LeRobot ACT checkpoint adapter for the Teleopit policy interface."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from lerobot_teleopit.data.action_codec import validate_canonical_actions
from lerobot_teleopit.policy.base import (
    ActionChunk,
    Observation,
    PolicyDescription,
    PolicyError,
)
from lerobot_teleopit.policy.manifest import PolicyManifest
from lerobot_teleopit.policy.temporal_ensemble import TemporalChunkEnsembler

IMAGE_KEY = "observation.images.d435i_rgb"
LOGGER = logging.getLogger(__name__)


class LeRobotPolicy:
    """Load an ACT model plus its official pre/postprocessor pipelines."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cuda",
        temporal_ensemble_coeff: float | None = 0.01,
    ) -> None:
        self._checkpoint = Path(checkpoint).expanduser().resolve()
        self.manifest = PolicyManifest.load(self._checkpoint)
        torch, config, policy, preprocessor, postprocessor = _load_act_components(
            self._checkpoint, device
        )
        _validate_runtime_config(config, self.manifest)
        self._torch = torch
        self._config = config
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._device = device
        self._hand_projection_warning_emitted = False
        self._temporal_ensembler = (
            None
            if temporal_ensemble_coeff is None
            else TemporalChunkEnsembler(
                chunk_size=self.manifest.chunk_size,
                action_fps=self.manifest.dataset_fps,
                coefficient=temporal_ensemble_coeff,
            )
        )
        if self._temporal_ensembler is None:
            LOGGER.warning("ACT temporal chunk aggregation is disabled")
        else:
            LOGGER.info(
                "ACT temporal chunk aggregation enabled: coefficient=%.6g horizon=%d fps=%d",
                self._temporal_ensembler.coefficient,
                self._temporal_ensembler.chunk_size,
                self._temporal_ensembler.action_fps,
            )

    def describe(self) -> PolicyDescription:
        return PolicyDescription(
            policy_type="act",
            policy_id=self.manifest.checkpoint_id,
            dataset_fps=self.manifest.dataset_fps,
            max_action_horizon=self.manifest.chunk_size,
        )

    def reset(self, session_id: str, task: str) -> None:
        del session_id, task
        self._policy.reset()
        if self._temporal_ensembler is not None:
            self._temporal_ensembler.reset()

    def get_action(self, observation: Observation) -> ActionChunk:
        image = _decode_jpeg(observation.jpeg_image)
        state = np.asarray(observation.state, dtype=np.float32)
        if state.shape != (68,) or not np.all(np.isfinite(state)):
            raise PolicyError(
                f"ACT observation.state must be finite float32[68], got {state.shape}"
            )
        quaternion_norm = float(np.linalg.norm(state[58:62]))
        if abs(quaternion_norm - 1.0) > 1e-3:
            raise PolicyError(
                f"ACT observation base quaternion norm must be near 1, got {quaternion_norm:.6g}"
            )
        torch = self._torch
        batch = {
            IMAGE_KEY: torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.state": torch.from_numpy(state.copy()),
        }
        processed = self._preprocessor(batch)
        device_type = torch.device(self._device).type
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=device_type,
                enabled=bool(self._config.use_amp),
            ),
        ):
            normalized = self._policy.predict_action_chunk(processed)
        physical = self._postprocessor(normalized)
        if not isinstance(physical, torch.Tensor):
            raise PolicyError(
                f"ACT postprocessor returned {type(physical).__name__}, expected Tensor"
            )
        actions = physical.detach().cpu().numpy()
        expected_shape = (1, self.manifest.chunk_size, 50)
        if actions.shape != expected_shape:
            raise PolicyError(f"ACT output shape {actions.shape} != {expected_shape}")
        hand_requires_projection = bool(
            np.any(actions[0, :, 36:48] < 0.0) or np.any(actions[0, :, 36:48] > 1.0)
        )
        try:
            canonical = _project_canonical_actions(
                actions[0],
                log_projection=not self._hand_projection_warning_emitted,
            )
        except ValueError as exc:
            raise PolicyError(f"ACT produced an invalid canonical action chunk: {exc}") from exc
        self._hand_projection_warning_emitted |= hand_requires_projection
        if self._temporal_ensembler is not None:
            try:
                canonical = self._temporal_ensembler.update(
                    canonical,
                    source_timestamp_ns=observation.onboard_monotonic_timestamp_ns,
                )
                canonical = _project_canonical_actions(canonical, log_projection=False)
            except ValueError as exc:
                raise PolicyError(f"ACT temporal chunk aggregation failed: {exc}") from exc
        return ActionChunk(actions=canonical)


def _load_act_components(checkpoint: Path, device: str) -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
    except ImportError as exc:
        raise RuntimeError(
            "ACT serving requires LeRobot training dependencies; "
            "install with `uv sync --extra dataset --extra train`"
        ) from exc
    parsed_device = torch.device(device)
    if parsed_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"ACT device {device!r} was requested but CUDA is unavailable; "
            "do not silently fall back to CPU"
        )
    if parsed_device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported ACT device: {device!r}")
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = device
    if config.type != "act":
        raise ValueError(f"Checkpoint config type must be 'act', got {config.type!r}")
    policy_class = get_policy_class("act")
    policy = policy_class.from_pretrained(
        checkpoint,
        config=config,
        local_files_only=True,
        strict=True,
    )
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return torch, config, policy, preprocessor, postprocessor


def _validate_runtime_config(config: Any, manifest: PolicyManifest) -> None:
    if config.chunk_size != manifest.chunk_size:
        raise ValueError(
            f"Runtime ACT chunk_size={config.chunk_size} != manifest {manifest.chunk_size}"
        )
    if config.n_action_steps != manifest.n_action_steps:
        raise ValueError(
            "Runtime ACT n_action_steps="
            f"{config.n_action_steps} != manifest {manifest.n_action_steps}"
        )
    expected_inputs = {
        IMAGE_KEY: ("VISUAL", (3, 480, 640)),
        "observation.state": ("STATE", (68,)),
    }
    actual_inputs = {
        name: (feature.type.value, tuple(feature.shape))
        for name, feature in config.input_features.items()
    }
    if actual_inputs != expected_inputs:
        raise ValueError(f"Runtime ACT input signature mismatch: {actual_inputs}")
    output = config.output_features.get("action")
    if output is None or output.type.value != "ACTION" or tuple(output.shape) != (50,):
        raise ValueError("Runtime ACT output signature must be action float[50]")


def _decode_jpeg(payload: bytes) -> np.ndarray:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise RuntimeError("ACT serving requires Pillow") from exc
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format != "JPEG":
                raise PolicyError(f"ACT image must be JPEG, got {image.format!r}")
            if image.size != (640, 480):
                raise PolicyError(f"ACT JPEG size must be 640x480, got {image.size}")
            rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    except (OSError, UnidentifiedImageError) as exc:
        raise PolicyError(f"Cannot decode ACT JPEG: {exc}") from exc
    if rgb.shape != (480, 640, 3):
        raise PolicyError(f"Decoded ACT image shape {rgb.shape} != (480, 640, 3)")
    return np.ascontiguousarray(rgb)


def _project_canonical_actions(
    values: object,
    *,
    log_projection: bool = True,
) -> np.ndarray:
    """Project ACT's unbounded hand head into the bounded canonical closure domain."""

    actions = np.asarray(values)
    if actions.ndim != 2 or actions.shape[1] != 50:
        raise ValueError(f"ACT canonical projection expects [T, 50], got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise ValueError("ACT output contains non-finite values")
    projected = np.asarray(actions, dtype=np.float32).copy()
    hand = projected[:, 36:48]
    minimum = float(np.min(hand))
    maximum = float(np.max(hand))
    if minimum < 0.0 or maximum > 1.0:
        if log_projection:
            LOGGER.warning(
                "Projecting ACT hand closure range [%.6g, %.6g] into [0, 1]; "
                "subsequent projections are not logged",
                minimum,
                maximum,
            )
        projected[:, 36:48] = np.clip(hand, 0.0, 1.0)
    return validate_canonical_actions(projected)
