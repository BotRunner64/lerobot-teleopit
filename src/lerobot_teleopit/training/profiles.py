"""Small, explicit defaults for each supported LeRobot training family."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_BACKBONE_WEIGHTS = "ResNet18_Weights.IMAGENET1K_V1"


@dataclass(frozen=True)
class TrainingProfile:
    policy_type: str
    display_name: str
    default_steps: int
    default_batch_size: int
    default_gradient_accumulation_steps: int
    default_workers: int
    default_save_every: int
    default_chunk_size: int
    default_action_steps: int
    max_chunk_size: int
    default_project: str
    training_steps_field: str | None
    policy_defaults: tuple[tuple[str, str], ...]

    def resolve_policy_options(
        self,
        overrides: tuple[tuple[str, str], ...],
    ) -> tuple[tuple[str, str], ...]:
        values = dict(self.policy_defaults)
        values.update(overrides)
        return tuple(values.items())


_PROFILES = {
    "act": TrainingProfile(
        policy_type="act",
        display_name="ACT",
        default_steps=150_000,
        default_batch_size=32,
        default_gradient_accumulation_steps=1,
        default_workers=4,
        default_save_every=25_000,
        default_chunk_size=50,
        default_action_steps=3,
        max_chunk_size=50,
        default_project="teleopit-act",
        training_steps_field=None,
        policy_defaults=(
            ("vision_backbone", "resnet18"),
            ("pretrained_backbone_weights", DEFAULT_BACKBONE_WEIGHTS),
        ),
    ),
    "groot": TrainingProfile(
        policy_type="groot",
        display_name="GR00T N1.7",
        default_steps=20_000,
        default_batch_size=1,
        default_gradient_accumulation_steps=8,
        default_workers=4,
        default_save_every=1_000,
        default_chunk_size=40,
        default_action_steps=40,
        max_chunk_size=40,
        default_project="teleopit-groot",
        training_steps_field="max_steps",
        policy_defaults=(
            ("base_model_path", "nvidia/GR00T-N1.7-3B"),
            ("embodiment_tag", "new_embodiment"),
            ("use_bf16", "true"),
            ("tune_llm", "false"),
            ("tune_visual", "false"),
            ("tune_projector", "true"),
            ("tune_diffusion_model", "true"),
            ("tune_vlln", "true"),
            ("optimizer_lr", "0.0001"),
            ("optimizer_weight_decay", "0.00001"),
            ("warmup_ratio", "0.05"),
        ),
    ),
}


def supported_training_policies() -> tuple[str, ...]:
    return tuple(sorted(_PROFILES))


def get_training_profile(policy_type: str) -> TrainingProfile:
    try:
        return _PROFILES[policy_type]
    except KeyError as exc:
        supported = ", ".join(supported_training_policies())
        raise ValueError(
            f"Unsupported training policy {policy_type!r}; supported: {supported}"
        ) from exc
