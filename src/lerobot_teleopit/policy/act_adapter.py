"""ACT-specific behavior for the shared LeRobot policy runtime."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from lerobot_teleopit.data.action_codec import MODEL_HAND_ACTION
from lerobot_teleopit.policy.adapter import (
    PolicyAdapter,
    build_standard_batch,
    processor_step_names,
    reconstruct_canonical_actions,
    unwrap_action_chunk,
    visual_feature_key,
)
from lerobot_teleopit.policy.base import Observation, PolicyError

LOGGER = logging.getLogger(__name__)


class ActAdapter(PolicyAdapter):
    policy_type = "act"

    def __init__(self, config: Any, manifest: Any) -> None:
        super().__init__(config, manifest)
        self._hand_projection_warning_emitted = False

    @classmethod
    def validate_checkpoint(cls, root: Path, config: dict[str, Any]) -> None:
        del config
        expected_pre = [
            "rename_observations_processor",
            "to_batch_processor",
            "device_processor",
            "teleopit_planar_relative_xy_absolute_z_rot6d_v1",
            "normalizer_processor",
        ]
        expected_post = ["unnormalizer_processor", "device_processor"]
        actual_pre = processor_step_names(root, "policy_preprocessor.json")
        actual_post = processor_step_names(root, "policy_postprocessor.json")
        if actual_pre != expected_pre:
            raise ValueError(f"ACT preprocessor steps must be {expected_pre}, got {actual_pre}")
        if actual_post != expected_post:
            raise ValueError(f"ACT postprocessor steps must be {expected_post}, got {actual_post}")

    def validate_config(self) -> None:
        if self.config.type != self.policy_type:
            raise ValueError(f"ACT adapter cannot load policy type {self.config.type!r}")
        if self.config.chunk_size != self.manifest.chunk_size:
            raise ValueError(
                f"Runtime ACT chunk_size={self.config.chunk_size} != manifest "
                f"{self.manifest.chunk_size}"
            )
        if self.config.n_action_steps != self.manifest.n_action_steps:
            raise ValueError(
                "Runtime ACT n_action_steps="
                f"{self.config.n_action_steps} != manifest {self.manifest.n_action_steps}"
            )
        visual_feature_key(self.config)

    def build_batch(self, observation: Observation, torch: Any) -> dict[str, object]:
        return build_standard_batch(
            observation,
            torch,
            image_key=visual_feature_key(self.config),
            include_task=False,
        )

    def adapt_actions(self, values: object, observation: Observation) -> np.ndarray:
        actions = unwrap_action_chunk(
            values,
            policy_type=self.policy_type,
            horizon=self.manifest.chunk_size,
        )
        hand_requires_projection = bool(
            np.any(actions[:, MODEL_HAND_ACTION] < 0.0)
            or np.any(actions[:, MODEL_HAND_ACTION] > 1.0)
        )
        if hand_requires_projection and not self._hand_projection_warning_emitted:
            LOGGER.warning(
                "Projecting ACT hand closure range [%.6g, %.6g] into [0, 1]; "
                "subsequent projections are not logged",
                float(np.min(actions[:, MODEL_HAND_ACTION])),
                float(np.max(actions[:, MODEL_HAND_ACTION])),
            )
        try:
            canonical = reconstruct_canonical_actions(
                actions,
                policy_type=self.policy_type,
                clip_hands=True,
                observation=observation,
            )
        except ValueError as exc:
            raise PolicyError(f"ACT produced an invalid canonical action chunk: {exc}") from exc
        self._hand_projection_warning_emitted |= hand_requires_projection
        return canonical
