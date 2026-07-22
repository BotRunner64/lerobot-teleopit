"""Small policy-specific boundary around the shared LeRobot runtime."""

from __future__ import annotations

import importlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from lerobot_teleopit.data.action_codec import validate_canonical_actions
from lerobot_teleopit.policy.base import ACTION_DIM, OBSERVATION_DIM, Observation, PolicyError

if TYPE_CHECKING:
    from lerobot_teleopit.policy.manifest import PolicyManifest


IMAGE_SIZE = (640, 480)
IMAGE_SHAPE = (480, 640, 3)
STATE_KEY = "observation.state"


class PolicyAdapter(ABC):
    """Translate between Teleopit's fixed contract and one LeRobot policy family."""

    policy_type: ClassVar[str]

    def __init__(self, config: Any, manifest: PolicyManifest) -> None:
        self.config = config
        self.manifest = manifest

    @classmethod
    @abstractmethod
    def validate_checkpoint(cls, root: Path, config: dict[str, Any]) -> None:
        """Validate policy-specific checkpoint files without loading model weights."""

    @abstractmethod
    def validate_config(self) -> None:
        """Validate the deserialized LeRobot runtime config before model loading."""

    @abstractmethod
    def build_batch(self, observation: Observation, torch: Any) -> dict[str, object]:
        """Build one unbatched LeRobot input for the official preprocessor."""

    def reset(self, policy: Any) -> None:
        policy.reset()

    @abstractmethod
    def adapt_actions(self, values: object, observation: Observation) -> np.ndarray:
        """Convert a postprocessed model chunk to canonical Teleopit actions."""


_ADAPTERS = {
    "act": ("lerobot_teleopit.policy.act_adapter", "ActAdapter"),
    "groot": ("lerobot_teleopit.policy.groot_adapter", "GrootAdapter"),
}


def supported_policy_types() -> tuple[str, ...]:
    return tuple(sorted(_ADAPTERS))


def get_adapter_class(policy_type: str) -> type[PolicyAdapter]:
    target = _ADAPTERS.get(policy_type)
    if target is None:
        supported = ", ".join(supported_policy_types())
        raise ValueError(f"Unsupported LeRobot policy type {policy_type!r}; supported: {supported}")
    module_name, class_name = target
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, class_name)
    if not isinstance(adapter_class, type) or not issubclass(adapter_class, PolicyAdapter):
        raise TypeError(f"Registered policy adapter {module_name}.{class_name} is invalid")
    return adapter_class


def decode_jpeg(payload: bytes) -> np.ndarray:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise RuntimeError("LeRobot policy serving requires Pillow") from exc
    try:
        from io import BytesIO

        with Image.open(BytesIO(payload)) as image:
            if image.format != "JPEG":
                raise PolicyError(f"Policy image must be JPEG, got {image.format!r}")
            if image.size != IMAGE_SIZE:
                raise PolicyError(f"Policy JPEG size must be 640x480, got {image.size}")
            rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    except (OSError, UnidentifiedImageError) as exc:
        raise PolicyError(f"Cannot decode policy JPEG: {exc}") from exc
    if rgb.shape != IMAGE_SHAPE:
        raise PolicyError(f"Decoded policy image shape {rgb.shape} != {IMAGE_SHAPE}")
    return np.ascontiguousarray(rgb)


def build_standard_batch(
    observation: Observation,
    torch: Any,
    *,
    image_key: str,
    include_task: bool,
) -> dict[str, object]:
    image = decode_jpeg(observation.jpeg_image)
    state = np.asarray(observation.state, dtype=np.float32).copy()
    if state.shape != (OBSERVATION_DIM,) or not np.all(np.isfinite(state)):
        raise PolicyError(
            f"Policy observation.state must be finite float32[{OBSERVATION_DIM}], got {state.shape}"
        )
    quaternion_norm = float(np.linalg.norm(state[58:62]))
    if abs(quaternion_norm - 1.0) > 1e-3:
        raise PolicyError(
            f"Policy observation base quaternion norm must be near 1, got {quaternion_norm:.6g}"
        )
    # q and -q encode the same rotation, but the learned policy normalizes their
    # components as ordinary scalars. Match the w-positive convention used by
    # the training observation states before passing the state to LeRobot.
    if state[58] < 0.0:
        state[58:62] *= -1.0
    batch: dict[str, object] = {
        image_key: torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255.0,
        STATE_KEY: torch.from_numpy(state),
    }
    if include_task:
        batch["task"] = observation.task
    return batch


def visual_feature_key(config: Any) -> str:
    image_keys = [
        key
        for key, feature in config.input_features.items()
        if getattr(getattr(feature, "type", None), "value", None) == "VISUAL"
    ]
    if len(image_keys) != 1:
        raise ValueError(f"Teleopit serving requires exactly one visual feature, got {image_keys}")
    return image_keys[0]


def unwrap_action_chunk(
    values: object,
    *,
    policy_type: str,
    horizon: int,
) -> np.ndarray:
    actions = np.asarray(values)
    expected = (1, horizon, ACTION_DIM)
    if actions.shape != expected:
        raise PolicyError(f"{policy_type} output shape {actions.shape} != {expected}")
    if not np.issubdtype(actions.dtype, np.number) or not np.all(np.isfinite(actions)):
        raise PolicyError(f"{policy_type} output must be finite numeric values")
    return np.ascontiguousarray(actions[0], dtype=np.float32)


def project_canonical_actions(
    values: object,
    *,
    policy_type: str,
    clip_hands: bool,
) -> np.ndarray:
    actions = np.asarray(values)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise ValueError(
            f"{policy_type} canonical projection expects [T, {ACTION_DIM}], "
            f"got {actions.shape}"
        )
    if not np.issubdtype(actions.dtype, np.number) or not np.all(np.isfinite(actions)):
        raise ValueError(f"{policy_type} output contains non-finite or non-numeric values")
    projected = np.asarray(actions, dtype=np.float32).copy()
    if clip_hands:
        projected[:, 36:48] = np.clip(projected[:, 36:48], 0.0, 1.0)
    return validate_canonical_actions(projected)


def processor_step_names(root: Path, filename: str) -> list[str]:
    path = root / filename
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid processor config {path}: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("steps"), list):
        raise ValueError(f"Processor config {path} must contain a steps list")
    names: list[str] = []
    for step in document["steps"]:
        if not isinstance(step, dict) or not isinstance(step.get("registry_name"), str):
            raise ValueError(f"Processor config {path} contains an invalid step")
        names.append(step["registry_name"])
        state_file = step.get("state_file")
        if state_file is not None and (
            not isinstance(state_file, str) or not (root / state_file).is_file()
        ):
            raise ValueError(f"Processor state file is missing for {path.name}: {state_file!r}")
    return names
