"""Teleopit policy-state and reference-action coordinate transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lerobot_teleopit.hand_calibration import HandCalibration

BODY_ACTION_DIM = 36
RAW_BODY_STATE_DIM = 68
BODY_JOINT_DIM = 29
HAND_DIM = 12
NECK_DIM = 2
POLICY_STATE_DIM = BODY_JOINT_DIM + HAND_DIM + NECK_DIM
CANONICAL_ACTION_DIM = 50
MODEL_ACTION_DIM = 52
ROOT_POSE = slice(0, 7)
ROOT_PLANAR_POSITION = slice(0, 2)
ROOT_HEIGHT = 2
ROOT_QUATERNION = slice(3, 7)
HAND_ACTION = slice(36, 48)
MODEL_ROOT_ROTATION_6D = slice(3, 9)
MODEL_NON_ROOT_ACTION = slice(9, MODEL_ACTION_DIM)
MODEL_HAND_ACTION = slice(38, 50)
QUATERNION_EPSILON = 1e-8
ROTATION_6D_EPSILON = 1e-8


@dataclass(frozen=True)
class EpisodeAnchor:
    """World-to-episode yaw/XY anchor derived from the first reference action."""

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


def _vector(name: str, values: object, elements: int) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != (elements,) or not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must be a numeric vector with shape [{elements}]")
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


def canonicalize_relative_quaternions(values: object, *, name: str) -> np.ndarray:
    """Use the shortest-arc sign convention for source-relative quaternions."""

    quaternions = normalize_quaternions(values, name=name).copy()
    quaternions[quaternions[:, 0] < 0.0] *= -1.0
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


def quaternion_rotate(quaternions: object, vectors: object) -> np.ndarray:
    q = normalize_quaternions(quaternions, name="rotation quaternion")
    v = _matrix("rotation vector", vectors, 3)
    if len(q) != len(v):
        if len(q) == 1:
            q = np.repeat(q, len(v), axis=0)
        elif len(v) == 1:
            v = np.repeat(v, len(q), axis=0)
        else:
            raise ValueError(f"quaternion/vector row mismatch: {len(q)} != {len(v)}")
    q_xyz = q[:, 1:]
    twice_cross = 2.0 * np.cross(q_xyz, v)
    return v + q[:, :1] * twice_cross + np.cross(q_xyz, twice_cross)


def quaternions_to_rotation_6d(values: object, *, name: str) -> np.ndarray:
    """Encode wxyz quaternions as the first two columns of their rotation matrices."""

    q = normalize_quaternions(values, name=name)
    w, x, y, z = q.T
    column0 = np.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ),
        axis=1,
    )
    column1 = np.stack(
        (
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ),
        axis=1,
    )
    return np.ascontiguousarray(np.concatenate((column0, column1), axis=1))


def rotation_6d_to_quaternions(values: object, *, name: str) -> np.ndarray:
    """Project 6D rotations onto SO(3) and return normalized wxyz quaternions."""

    rotation = _matrix(name, values, 6)
    first = rotation[:, :3]
    first_norm = np.linalg.norm(first, axis=1)
    if np.any(first_norm < ROTATION_6D_EPSILON):
        raise ValueError(f"{name} contains a near-zero first rotation vector")
    basis0 = first / first_norm[:, None]

    second = rotation[:, 3:6]
    orthogonal = second - np.sum(basis0 * second, axis=1, keepdims=True) * basis0
    second_norm = np.linalg.norm(orthogonal, axis=1)
    if np.any(second_norm < ROTATION_6D_EPSILON):
        raise ValueError(f"{name} contains collinear rotation vectors")
    basis1 = orthogonal / second_norm[:, None]
    basis2 = np.cross(basis0, basis1)
    matrices = np.stack((basis0, basis1, basis2), axis=2)
    quaternions = _rotation_matrices_to_quaternions(matrices)
    return canonicalize_relative_quaternions(quaternions, name=name)


def _rotation_matrices_to_quaternions(matrices: np.ndarray) -> np.ndarray:
    quaternions = np.empty((len(matrices), 4), dtype=np.float64)
    for index, matrix in enumerate(matrices):
        trace = float(np.trace(matrix))
        if trace > 0.0:
            scale = 2.0 * np.sqrt(trace + 1.0)
            quaternions[index] = (
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            )
        elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
            scale = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
            quaternions[index] = (
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            )
        elif matrix[1, 1] > matrix[2, 2]:
            scale = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
            quaternions[index] = (
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            )
        else:
            scale = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
            quaternions[index] = (
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            )
    return normalize_quaternions(quaternions, name="decoded rotation quaternion")


def quaternion_yaw(quaternion: object) -> float:
    return float(
        quaternion_yaws(
            np.asarray(quaternion).reshape(1, 4),
            name="anchor quaternion",
        )[0]
    )


def quaternion_yaws(values: object, *, name: str) -> np.ndarray:
    """Return gravity-aligned yaw angles for one or more wxyz quaternions."""

    q = normalize_quaternions(values, name=name)
    w, x, y, z = q.T
    return np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _yaw_quaternion(yaw: float) -> np.ndarray:
    half = yaw * 0.5
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def localize_reference_actions(
    body_actions: object,
) -> tuple[np.ndarray, EpisodeAnchor]:
    """Express absolute reference actions in the first reference's yaw/XY frame."""

    body = _matrix("action", body_actions, BODY_ACTION_DIM).copy()
    if len(body) == 0:
        raise ValueError("An episode must contain at least one frame")
    body_quaternions = enforce_quaternion_sign_continuity(
        body[:, ROOT_QUATERNION], name="action root quaternion"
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
    body[:, ROOT_QUATERNION] = enforce_quaternion_sign_continuity(
        body[:, ROOT_QUATERNION], name="localized action root quaternion"
    )
    return body.astype(np.float32), anchor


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
    commands = _matrix("action.hand", raw_commands, HAND_DIM)
    closure = _raw_hand_to_closure(commands, calibration)
    minimum = float(np.min(closure))
    maximum = float(np.max(closure))
    if minimum < -calibration.range_tolerance or maximum > 1.0 + calibration.range_tolerance:
        raise ValueError(
            "action.hand is outside the configured open/close range: "
            f"closure range [{minimum:.6g}, {maximum:.6g}]"
        )
    return np.clip(closure, 0.0, 1.0).astype(np.float32)


def normalize_hand_states(raw_states: object, calibration: HandCalibration) -> np.ndarray:
    """Map physical hand readback to closure, saturating sensor overshoot."""

    states = _matrix("observation.state.hand", raw_states, HAND_DIM)
    return np.clip(_raw_hand_to_closure(states, calibration), 0.0, 1.0).astype(np.float32)


def _raw_hand_to_closure(values: np.ndarray, calibration: HandCalibration) -> np.ndarray:
    opened = np.tile(np.asarray(calibration.open_raw, dtype=np.float64), 2)
    closed = np.tile(np.asarray(calibration.close_raw, dtype=np.float64), 2)
    return (opened - values) / (opened - closed)


def denormalize_hand_actions(closures: object, calibration: HandCalibration) -> np.ndarray:
    closure = _matrix("canonical hand closure", closures, HAND_DIM)
    if float(np.min(closure)) < 0.0 or float(np.max(closure)) > 1.0:
        raise ValueError("canonical hand closure values must be within [0, 1]")
    opened = np.tile(np.asarray(calibration.open_raw, dtype=np.float64), 2)
    closed = np.tile(np.asarray(calibration.close_raw, dtype=np.float64), 2)
    return (opened - closure * (opened - closed)).astype(np.float32)


def build_policy_states(
    raw_body_states: object,
    raw_hand_states: object,
    neck_states: object,
    calibration: HandCalibration,
) -> np.ndarray:
    body = _matrix("observation.state", raw_body_states, RAW_BODY_STATE_DIM)
    hand = normalize_hand_states(raw_hand_states, calibration)
    neck = _matrix("observation.state.neck", neck_states, NECK_DIM)
    if not (len(body) == len(hand) == len(neck)):
        raise ValueError(
            f"state frame mismatch: body={len(body)}, hand={len(hand)}, neck={len(neck)}"
        )
    state = np.concatenate((body[:, :BODY_JOINT_DIM], hand, neck), axis=1)
    if state.shape[1] != POLICY_STATE_DIM:
        raise AssertionError(f"canonical policy state must be {POLICY_STATE_DIM}D")
    return np.ascontiguousarray(state, dtype=np.float32)


def build_policy_state(
    body_joint_positions: object,
    raw_hand_state: object,
    neck_state: object,
    calibration: HandCalibration,
) -> np.ndarray:
    body = _vector("body_joint_positions", body_joint_positions, BODY_JOINT_DIM)
    hand = normalize_hand_states(
        _vector("dex_state", raw_hand_state, HAND_DIM)[None],
        calibration,
    )[0]
    neck = _vector("neck_state", neck_state, NECK_DIM)
    return np.ascontiguousarray(np.concatenate((body, hand, neck)), dtype=np.float32)


def encode_canonical_actions(
    localized_body: object,
    raw_hand: object,
    neck_degrees: object,
    calibration: HandCalibration,
) -> np.ndarray:
    body = _matrix("localized action", localized_body, BODY_ACTION_DIM)
    hand = normalize_hand_actions(raw_hand, calibration)
    neck = _matrix("action.neck", neck_degrees, NECK_DIM)
    if not (len(body) == len(hand) == len(neck)):
        raise ValueError(
            f"action frame mismatch: body={len(body)}, hand={len(hand)}, neck={len(neck)}"
        )
    canonical = np.concatenate((body, hand, neck), axis=1).astype(np.float32)
    return validate_canonical_actions(canonical)


def decode_canonical_actions(
    canonical_actions: object,
    anchor: EpisodeAnchor,
    calibration: HandCalibration,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    canonical = validate_canonical_actions(canonical_actions)
    body = delocalize_body_actions(canonical[:, :BODY_ACTION_DIM], anchor)
    hand = denormalize_hand_actions(canonical[:, HAND_ACTION], calibration)
    return body, hand, canonical[:, 48:50].copy()


def validate_canonical_actions(values: object) -> np.ndarray:
    actions = _matrix("canonical action", values, CANONICAL_ACTION_DIM)
    actions[:, ROOT_QUATERNION] = enforce_quaternion_sign_continuity(
        actions[:, ROOT_QUATERNION], name="canonical action root quaternion"
    )
    _validate_hand_closure(actions[:, HAND_ACTION])
    return np.ascontiguousarray(actions, dtype=np.float32)


def validate_model_actions(values: object) -> np.ndarray:
    actions = _matrix("planar-relative model action", values, MODEL_ACTION_DIM)
    rotation_6d_to_quaternions(
        actions[:, MODEL_ROOT_ROTATION_6D],
        name="source-relative root rotation 6D",
    )
    _validate_hand_closure(actions[:, MODEL_HAND_ACTION])
    return np.ascontiguousarray(actions, dtype=np.float32)


def _validate_hand_closure(hand: np.ndarray) -> None:
    if float(np.min(hand)) < 0.0 or float(np.max(hand)) > 1.0:
        raise ValueError("canonical hand closure values must be within [0, 1]")


def reference_actions_to_model_actions(values: object) -> np.ndarray:
    """Convert a reference chunk to planar-relative XY and absolute-height labels."""

    actions = validate_canonical_actions(values)
    anchors = np.repeat(actions[:1, ROOT_POSE], len(actions), axis=0)
    model_actions = reference_action_pairs_to_model_actions(anchors, actions)
    model_actions[0, ROOT_PLANAR_POSITION] = 0.0
    model_actions[0, MODEL_ROOT_ROTATION_6D] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    return validate_model_actions(model_actions)


def reference_action_pairs_to_model_actions(
    anchor_root_poses: object,
    target_actions: object,
) -> np.ndarray:
    """Convert independent anchor/target pairs; used for training-stat calculation."""

    anchors = _matrix("source reference root pose", anchor_root_poses, 7)
    targets = _matrix("target reference action", target_actions, CANONICAL_ACTION_DIM)
    if len(anchors) != len(targets):
        raise ValueError(f"anchor/target row mismatch: {len(anchors)} != {len(targets)}")
    anchor_q = normalize_quaternions(anchors[:, 3:7], name="source reference quaternion")
    target_q = normalize_quaternions(
        targets[:, ROOT_QUATERNION], name="target reference quaternion"
    )
    inverse_anchor_q = quaternion_conjugate(anchor_q)
    anchor_yaw = quaternion_yaws(anchor_q, name="source reference quaternion")
    cosine = np.cos(anchor_yaw)
    sine = np.sin(anchor_yaw)
    translated_xy = targets[:, ROOT_PLANAR_POSITION] - anchors[:, ROOT_PLANAR_POSITION]
    relative_quaternion = quaternion_multiply(inverse_anchor_q, target_q)

    model_actions = np.empty((len(targets), MODEL_ACTION_DIM), dtype=np.float64)
    model_actions[:, 0] = cosine * translated_xy[:, 0] + sine * translated_xy[:, 1]
    model_actions[:, 1] = -sine * translated_xy[:, 0] + cosine * translated_xy[:, 1]
    model_actions[:, ROOT_HEIGHT] = targets[:, ROOT_HEIGHT]
    model_actions[:, MODEL_ROOT_ROTATION_6D] = quaternions_to_rotation_6d(
        relative_quaternion,
        name="source-relative root quaternion",
    )
    model_actions[:, MODEL_NON_ROOT_ACTION] = targets[:, ROOT_POSE.stop :]
    return np.ascontiguousarray(model_actions, dtype=np.float32)


def model_actions_to_reference_actions(
    values: object,
    source_reference_root_pose: object,
    *,
    enforce_source_identity: bool = True,
) -> np.ndarray:
    """Reconstruct canonical 50D reference actions from a 52D model chunk."""

    model_actions = validate_model_actions(values)
    anchor = _vector("source_reference_root_pose", source_reference_root_pose, 7)
    anchor_q = normalize_quaternions(
        anchor[None, 3:7], name="source reference root quaternion"
    )[0]
    relative_xy = model_actions[:, ROOT_PLANAR_POSITION].astype(np.float64)
    absolute_height = model_actions[:, ROOT_HEIGHT].astype(np.float64)
    relative_quaternion = rotation_6d_to_quaternions(
        model_actions[:, MODEL_ROOT_ROTATION_6D],
        name="source-relative root rotation 6D",
    )
    if enforce_source_identity:
        relative_xy = relative_xy.copy()
        relative_quaternion = relative_quaternion.copy()
        relative_xy[0] = 0.0
        relative_quaternion[0] = [1.0, 0.0, 0.0, 0.0]

    canonical = np.empty((len(model_actions), CANONICAL_ACTION_DIM), dtype=np.float64)
    anchor_yaw = quaternion_yaw(anchor_q)
    cosine = np.cos(anchor_yaw)
    sine = np.sin(anchor_yaw)
    canonical[:, 0] = anchor[0] + cosine * relative_xy[:, 0] - sine * relative_xy[:, 1]
    canonical[:, 1] = anchor[1] + sine * relative_xy[:, 0] + cosine * relative_xy[:, 1]
    canonical[:, ROOT_HEIGHT] = absolute_height
    anchor_q_rows = np.repeat(anchor_q[None], len(model_actions), axis=0)
    canonical[:, ROOT_QUATERNION] = quaternion_multiply(
        anchor_q_rows,
        relative_quaternion,
    )
    canonical[:, ROOT_POSE.stop :] = model_actions[:, MODEL_NON_ROOT_ACTION]
    return validate_canonical_actions(canonical)


def quaternion_angular_error(left: object, right: object) -> np.ndarray:
    lhs = normalize_quaternions(left, name="left quaternion")
    rhs = normalize_quaternions(right, name="right quaternion")
    if lhs.shape != rhs.shape:
        raise ValueError(f"quaternion shape mismatch: {lhs.shape} != {rhs.shape}")
    dots = np.clip(np.abs(np.sum(lhs * rhs, axis=1)), 0.0, 1.0)
    return 2.0 * np.arccos(dots)
