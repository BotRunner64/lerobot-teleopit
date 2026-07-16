"""Canonical 50D action codec and episode-local yaw transform."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lerobot_teleopit.hand_calibration import HandCalibration

BODY_ACTION_DIM = 36
STATE_DIM = 68
CANONICAL_ACTION_DIM = 50
ROOT_QUATERNION = slice(3, 7)
STATE_QUATERNION = slice(58, 62)
QUATERNION_EPSILON = 1e-8


@dataclass(frozen=True)
class EpisodeAnchor:
    """World-to-local yaw/XY anchor derived from the first reference action."""

    position_xy: tuple[float, float]
    yaw: float

    def to_dict(self) -> dict[str, object]:
        return {"position_xy": list(self.position_xy), "yaw_rad": self.yaw}


def _matrix(name: str, values: object, columns: int) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N, {columns}], got {array.shape}")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype={array.dtype}")
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def normalize_quaternions(values: object, *, name: str) -> np.ndarray:
    quaternions = _matrix(name, values, 4)
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(norms < QUATERNION_EPSILON):
        bad = int(np.flatnonzero(norms < QUATERNION_EPSILON)[0])
        raise ValueError(f"{name}[{bad}] has a near-zero norm")
    return quaternions / norms[:, None]


def enforce_quaternion_sign_continuity(values: object, *, name: str) -> np.ndarray:
    quaternions = normalize_quaternions(values, name=name).copy()
    for index in range(1, len(quaternions)):
        if float(np.dot(quaternions[index - 1], quaternions[index])) < 0.0:
            quaternions[index] *= -1.0
    return quaternions


def quaternion_conjugate(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )


def quaternion_yaw(quaternion: object) -> float:
    q = normalize_quaternions(np.asarray(quaternion).reshape(1, 4), name="anchor quaternion")[0]
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _yaw_quaternion(yaw: float) -> np.ndarray:
    half = yaw * 0.5
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def localize_episode(
    body_actions: object,
    states: object,
) -> tuple[np.ndarray, np.ndarray, EpisodeAnchor]:
    """Transform root action and base orientation into the first-frame yaw/XY frame."""

    body = _matrix("action", body_actions, BODY_ACTION_DIM).copy()
    state = _matrix("observation.state", states, STATE_DIM).copy()
    if len(body) == 0 or len(state) == 0:
        raise ValueError("An episode must contain at least one frame")
    if len(body) != len(state):
        raise ValueError(f"action/state frame mismatch: {len(body)} != {len(state)}")

    body_quaternions = enforce_quaternion_sign_continuity(
        body[:, ROOT_QUATERNION], name="action root quaternion"
    )
    state_quaternions = enforce_quaternion_sign_continuity(
        state[:, STATE_QUATERNION], name="state base quaternion"
    )
    anchor = EpisodeAnchor(
        position_xy=(float(body[0, 0]), float(body[0, 1])),
        yaw=quaternion_yaw(body_quaternions[0]),
    )

    cosine = np.cos(anchor.yaw)
    sine = np.sin(anchor.yaw)
    translated = body[:, :2] - np.asarray(anchor.position_xy)
    body[:, 0] = cosine * translated[:, 0] + sine * translated[:, 1]
    body[:, 1] = -sine * translated[:, 0] + cosine * translated[:, 1]

    inverse_yaw = quaternion_conjugate(_yaw_quaternion(anchor.yaw))
    body[:, ROOT_QUATERNION] = quaternion_multiply(inverse_yaw, body_quaternions)
    state[:, STATE_QUATERNION] = quaternion_multiply(inverse_yaw, state_quaternions)
    body[:, ROOT_QUATERNION] = enforce_quaternion_sign_continuity(
        body[:, ROOT_QUATERNION], name="localized action root quaternion"
    )
    state[:, STATE_QUATERNION] = enforce_quaternion_sign_continuity(
        state[:, STATE_QUATERNION], name="localized state base quaternion"
    )
    return body.astype(np.float32), state.astype(np.float32), anchor


def delocalize_body_actions(local_actions: object, anchor: EpisodeAnchor) -> np.ndarray:
    body = _matrix("localized action", local_actions, BODY_ACTION_DIM).copy()
    local_quaternions = enforce_quaternion_sign_continuity(
        body[:, ROOT_QUATERNION], name="localized action root quaternion"
    )
    cosine = np.cos(anchor.yaw)
    sine = np.sin(anchor.yaw)
    local_xy = body[:, :2].copy()
    body[:, 0] = cosine * local_xy[:, 0] - sine * local_xy[:, 1] + anchor.position_xy[0]
    body[:, 1] = sine * local_xy[:, 0] + cosine * local_xy[:, 1] + anchor.position_xy[1]
    body[:, ROOT_QUATERNION] = quaternion_multiply(_yaw_quaternion(anchor.yaw), local_quaternions)
    body[:, ROOT_QUATERNION] = enforce_quaternion_sign_continuity(
        body[:, ROOT_QUATERNION], name="delocalized action root quaternion"
    )
    return body.astype(np.float32)


def normalize_hand_actions(raw_commands: object, calibration: HandCalibration) -> np.ndarray:
    commands = _matrix("action.hand", raw_commands, 12)
    opened = np.tile(np.asarray(calibration.open_raw, dtype=np.float64), 2)
    closed = np.tile(np.asarray(calibration.close_raw, dtype=np.float64), 2)
    closure = (opened - commands) / (opened - closed)
    minimum = float(np.min(closure))
    maximum = float(np.max(closure))
    if minimum < -calibration.range_tolerance or maximum > 1.0 + calibration.range_tolerance:
        raise ValueError(
            "action.hand is outside the configured open/close range: "
            f"closure range [{minimum:.6g}, {maximum:.6g}]"
        )
    return np.clip(closure, 0.0, 1.0).astype(np.float32)


def denormalize_hand_actions(closures: object, calibration: HandCalibration) -> np.ndarray:
    closure = _matrix("canonical hand closure", closures, 12)
    if float(np.min(closure)) < 0.0 or float(np.max(closure)) > 1.0:
        raise ValueError("canonical hand closure values must be within [0, 1]")
    opened = np.tile(np.asarray(calibration.open_raw, dtype=np.float64), 2)
    closed = np.tile(np.asarray(calibration.close_raw, dtype=np.float64), 2)
    return (opened - closure * (opened - closed)).astype(np.float32)


def encode_canonical_actions(
    localized_body: object,
    raw_hand: object,
    neck_degrees: object,
    calibration: HandCalibration,
) -> np.ndarray:
    body = _matrix("localized action", localized_body, BODY_ACTION_DIM)
    hand = normalize_hand_actions(raw_hand, calibration)
    neck = _matrix("action.neck", neck_degrees, 2)
    if not (len(body) == len(hand) == len(neck)):
        raise ValueError(
            f"action frame mismatch: body={len(body)}, hand={len(hand)}, neck={len(neck)}"
        )
    canonical = np.concatenate((body, hand, neck), axis=1).astype(np.float32)
    validate_canonical_actions(canonical)
    return canonical


def decode_canonical_actions(
    canonical_actions: object,
    anchor: EpisodeAnchor,
    calibration: HandCalibration,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    canonical = validate_canonical_actions(canonical_actions)
    body = delocalize_body_actions(canonical[:, :36], anchor)
    hand = denormalize_hand_actions(canonical[:, 36:48], calibration)
    return body, hand, canonical[:, 48:50].copy()


def validate_canonical_actions(values: object) -> np.ndarray:
    actions = _matrix("canonical action", values, CANONICAL_ACTION_DIM)
    actions[:, ROOT_QUATERNION] = enforce_quaternion_sign_continuity(
        actions[:, ROOT_QUATERNION], name="canonical action root quaternion"
    )
    hand = actions[:, 36:48]
    if float(np.min(hand)) < 0.0 or float(np.max(hand)) > 1.0:
        raise ValueError("canonical hand closure values must be within [0, 1]")
    return np.ascontiguousarray(actions, dtype=np.float32)


def quaternion_angular_error(left: object, right: object) -> np.ndarray:
    lhs = normalize_quaternions(left, name="left quaternion")
    rhs = normalize_quaternions(right, name="right quaternion")
    if lhs.shape != rhs.shape:
        raise ValueError(f"quaternion shape mismatch: {lhs.shape} != {rhs.shape}")
    dots = np.clip(np.abs(np.sum(lhs * rhs, axis=1)), 0.0, 1.0)
    return 2.0 * np.arccos(dots)
