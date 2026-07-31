"""LeRobot processor for planar-relative root pose with absolute height."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from lerobot.processor import ProcessorStep, ProcessorStepRegistry
from lerobot.types import EnvTransition, TransitionKey

from lerobot_teleopit.policy.base import ACTION_DIM, MODEL_ACTION_DIM, ROOT_POSE_REPRESENTATION

PROCESSOR_STEP_NAME = "teleopit_planar_relative_xy_absolute_z_rot6d_v1"
_QUATERNION_EPSILON = 1e-8


def _normalize_quaternion(value: torch.Tensor, *, name: str) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    if bool(torch.any(~torch.isfinite(norm))) or bool(torch.any(norm < _QUATERNION_EPSILON)):
        raise ValueError(f"{name} contains an invalid quaternion")
    return value / norm


def _quaternion_conjugate(value: torch.Tensor) -> torch.Tensor:
    return torch.cat((value[..., :1], -value[..., 1:]), dim=-1)


def _quaternion_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    lw, lx, ly, lz = left.unbind(dim=-1)
    rw, rx, ry, rz = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def _quaternion_to_rotation_6d(quaternion: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quaternion.unbind(dim=-1)
    column0 = torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ),
        dim=-1,
    )
    column1 = torch.stack(
        (
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ),
        dim=-1,
    )
    return torch.cat((column0, column1), dim=-1)


def planar_relative_root_actions(action: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., T, 50]`` actions to relative XY and absolute-Z labels."""

    if not torch.is_tensor(action) or not action.dtype.is_floating_point:
        raise TypeError("Teleopit action must be a floating-point Tensor")
    if action.shape[-1] != ACTION_DIM:
        raise ValueError(
            f"Teleopit action last dimension must be {ACTION_DIM}, got {tuple(action.shape)}"
        )
    if action.ndim not in {1, 2, 3}:
        raise ValueError("Teleopit action must have shape [50], [T,50], or [B,T,50]")
    if bool(torch.any(~torch.isfinite(action))):
        raise ValueError("Teleopit action contains non-finite values")

    original_ndim = action.ndim
    if original_ndim == 1:
        batch = action.reshape(1, 1, ACTION_DIM)
    elif original_ndim == 2:
        batch = action.unsqueeze(0)
    else:
        batch = action

    result = batch.new_empty((*batch.shape[:-1], MODEL_ACTION_DIM))
    anchor_xy = batch[:, :1, :2]
    anchor_quaternion = _normalize_quaternion(
        batch[:, :1, 3:7], name="source reference quaternion"
    )
    target_quaternion = _normalize_quaternion(
        batch[:, :, 3:7], name="target reference quaternion"
    )
    inverse_anchor = _quaternion_conjugate(anchor_quaternion)
    anchor_w, anchor_x, anchor_y, anchor_z = anchor_quaternion.unbind(dim=-1)
    anchor_yaw = torch.atan2(
        2.0 * (anchor_w * anchor_z + anchor_x * anchor_y),
        1.0 - 2.0 * (anchor_y * anchor_y + anchor_z * anchor_z),
    )
    cosine = torch.cos(anchor_yaw)
    sine = torch.sin(anchor_yaw)
    translated_xy = batch[:, :, :2] - anchor_xy
    result[:, :, 0] = cosine * translated_xy[:, :, 0] + sine * translated_xy[:, :, 1]
    result[:, :, 1] = -sine * translated_xy[:, :, 0] + cosine * translated_xy[:, :, 1]
    result[:, :, 2] = batch[:, :, 2]
    relative_quaternion = _normalize_quaternion(
        _quaternion_multiply(inverse_anchor, target_quaternion),
        name="source-relative quaternion",
    )
    result[:, :, 3:9] = _quaternion_to_rotation_6d(relative_quaternion)
    result[:, :, 9:] = batch[:, :, 7:]
    result[:, 0, :2] = 0.0
    result[:, 0, 3:9] = result.new_tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    if original_ndim == 1:
        return result[0, 0]
    if original_ndim == 2:
        return result[0]
    return result


@ProcessorStepRegistry.register(name=PROCESSOR_STEP_NAME)
@dataclass
class PlanarRelativeRootProcessorStep(ProcessorStep):
    """Transform only training actions; observation-only inference is a no-op."""

    representation: str = ROOT_POSE_REPRESENTATION

    def __post_init__(self) -> None:
        if self.representation != ROOT_POSE_REPRESENTATION:
            raise ValueError(
                "Unsupported Teleopit root-pose representation "
                f"{self.representation!r}"
            )

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition
        transition[TransitionKey.ACTION] = planar_relative_root_actions(action)
        return transition

    def transform_features(self, features: dict[Any, Any]) -> dict[Any, Any]:
        return features

    def get_config(self) -> dict[str, Any]:
        return {"representation": self.representation}
