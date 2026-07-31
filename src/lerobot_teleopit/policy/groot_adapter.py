"""GR00T N1.7 behavior for the shared LeRobot policy runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from lerobot_teleopit.policy.adapter import (
    PolicyAdapter,
    build_standard_batch,
    processor_step_names,
    reconstruct_canonical_actions,
    unwrap_action_chunk,
    visual_feature_key,
)
from lerobot_teleopit.policy.base import (
    MODEL_ACTION_DIM,
    OBSERVATION_DIM,
    Observation,
    PolicyError,
)


class GrootAdapter(PolicyAdapter):
    policy_type = "groot"
    max_action_horizon = 40

    @classmethod
    def validate_checkpoint(cls, root: Path, config: dict[str, Any]) -> None:
        base_model = str(config.get("base_model_path", "")).lower()
        if "n1.5" in base_model or "n1_5" in base_model:
            raise ValueError("GR00T N1.5 checkpoints are not supported; use GR00T N1.7")
        cls._validate_dimension(config, "max_state_dim", OBSERVATION_DIM)
        cls._validate_dimension(config, "max_action_dim", MODEL_ACTION_DIM)
        chunk_size = config.get("chunk_size")
        n_action_steps = config.get("n_action_steps")
        if (
            not isinstance(chunk_size, int)
            or isinstance(chunk_size, bool)
            or not 1 <= chunk_size <= cls.max_action_horizon
        ):
            raise ValueError(
                f"GR00T N1.7 chunk_size must be in [1, {cls.max_action_horizon}], "
                f"got {chunk_size!r}"
            )
        if (
            not isinstance(n_action_steps, int)
            or isinstance(n_action_steps, bool)
            or not 1 <= n_action_steps <= chunk_size
        ):
            raise ValueError(
                "GR00T N1.7 n_action_steps must be in [1, chunk_size], "
                f"got {n_action_steps!r}"
            )
        pre_steps = processor_step_names(root, "policy_preprocessor.json")
        post_steps = processor_step_names(root, "policy_postprocessor.json")
        required_pre = {
            "teleopit_planar_relative_xy_absolute_z_rot6d_v1",
            "groot_n1_7_pack_inputs_v1",
            "groot_n1_7_vlm_encode_v1",
        }
        if not required_pre.issubset(pre_steps):
            missing = sorted(required_pre - set(pre_steps))
            raise ValueError(f"GR00T N1.7 preprocessor is missing steps {missing}")
        action_decoders = {
            "groot_n1_7_action_decode_v1",
            "groot_action_unpack_unnormalize_v2",
        }
        if not action_decoders.intersection(post_steps):
            raise ValueError("GR00T N1.7 postprocessor has no supported action decoder")

    @staticmethod
    def _validate_dimension(config: dict[str, Any], name: str, minimum: int) -> None:
        value = config.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"GR00T {name} must be an integer at least {minimum}, got {value!r}")

    def validate_config(self) -> None:
        if self.config.type != self.policy_type:
            raise ValueError(f"GR00T adapter cannot load policy type {self.config.type!r}")
        if self.config.chunk_size != self.manifest.chunk_size:
            raise ValueError(
                f"Runtime GR00T chunk_size={self.config.chunk_size} != manifest "
                f"{self.manifest.chunk_size}"
            )
        if self.config.n_action_steps != self.manifest.n_action_steps:
            raise ValueError(
                "Runtime GR00T n_action_steps="
                f"{self.config.n_action_steps} != manifest {self.manifest.n_action_steps}"
            )
        if self.config.max_state_dim < OBSERVATION_DIM:
            raise ValueError(f"GR00T max_state_dim must be at least {OBSERVATION_DIM}")
        if self.config.max_action_dim < MODEL_ACTION_DIM:
            raise ValueError(f"GR00T max_action_dim must be at least {MODEL_ACTION_DIM}")
        visual_feature_key(self.config)
        from lerobot.policies.groot.configuration_groot import (
            GROOT_N1_5,
            infer_groot_model_version,
        )

        if infer_groot_model_version(self.config.base_model_path) == GROOT_N1_5:
            raise ValueError("GR00T N1.5 checkpoints are not supported; use GR00T N1.7")

    def build_batch(self, observation: Observation, torch: Any) -> dict[str, object]:
        return build_standard_batch(
            observation,
            torch,
            image_key=visual_feature_key(self.config),
            include_task=True,
        )

    def adapt_actions(self, values: object, observation: Observation) -> np.ndarray:
        actions = unwrap_action_chunk(
            values,
            policy_type=self.policy_type,
            horizon=self.config.n_action_steps,
        )
        try:
            return reconstruct_canonical_actions(
                actions,
                policy_type=self.policy_type,
                clip_hands=False,
                observation=observation,
            )
        except ValueError as exc:
            raise PolicyError(f"GR00T produced an invalid canonical action chunk: {exc}") from exc
