from __future__ import annotations

import numpy as np
import pytest

from lerobot_teleopit.data.action_codec import (
    build_policy_states,
    decode_canonical_actions,
    encode_canonical_actions,
    localize_reference_actions,
    model_actions_to_reference_actions,
    quaternion_angular_error,
    reference_actions_to_model_actions,
)
from lerobot_teleopit.hand_calibration import HandCalibration


def _yaw_quaternion(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)


def _axis_angle_quaternion(axis: list[float], angle: float) -> np.ndarray:
    unit_axis = np.asarray(axis, dtype=np.float64)
    unit_axis /= np.linalg.norm(unit_axis)
    return np.asarray(
        [np.cos(angle / 2), *(unit_axis * np.sin(angle / 2))],
        dtype=np.float32,
    )


def _episode() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yaws = np.array([0.8, 0.9, 1.0], dtype=np.float32)
    body = np.zeros((3, 36), dtype=np.float32)
    body[:, :3] = [[2.0, -3.0, 0.78], [2.1, -2.9, 0.79], [2.2, -2.8, 0.8]]
    body[:, 3:7] = np.stack([_yaw_quaternion(float(yaw)) for yaw in yaws])
    body[1, 3:7] *= -1.0
    body[:, 7:] = np.arange(29, dtype=np.float32) / 100.0

    state = np.arange(3 * 68, dtype=np.float32).reshape(3, 68) / 100.0
    calibration = HandCalibration.load()
    opened = np.tile(np.asarray(calibration.open_raw, dtype=np.float32), 2)
    closed = np.tile(np.asarray(calibration.close_raw, dtype=np.float32), 2)
    closure = np.array([[0.0] * 12, [0.5] * 12, [1.0] * 12], dtype=np.float32)
    hand = opened - closure * (opened - closed)
    neck = np.array([[-10.0, 2.0], [5.0, 20.0], [17.5, 35.0]], dtype=np.float32)
    return body, state, hand, neck


def test_episode_round_trip_preserves_physical_actions() -> None:
    body, _, hand, neck = _episode()
    calibration = HandCalibration.load()

    local_body, anchor = localize_reference_actions(body)
    canonical = encode_canonical_actions(local_body, hand, neck, calibration)
    decoded_body, decoded_hand, decoded_neck = decode_canonical_actions(
        canonical, anchor, calibration
    )

    assert canonical.shape == (3, 50)
    assert canonical.dtype == np.float32
    np.testing.assert_allclose(local_body[0, :2], 0.0, atol=1e-6)
    np.testing.assert_allclose(local_body[0, 3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(decoded_body[:, :3], body[:, :3], atol=2e-6)
    np.testing.assert_allclose(decoded_body[:, 7:], body[:, 7:], atol=1e-6)
    np.testing.assert_allclose(decoded_hand, hand, atol=2e-5)
    np.testing.assert_allclose(decoded_neck, neck, atol=1e-6)
    assert np.max(quaternion_angular_error(decoded_body[:, 3:7], body[:, 3:7])) < 1e-6
    assert np.all(np.sum(canonical[:-1, 3:7] * canonical[1:, 3:7], axis=1) > 0.0)


def test_policy_state_keeps_body_joint_positions_and_adds_dex_and_neck() -> None:
    _, body_state, hand_state, neck_state = _episode()

    policy_state = build_policy_states(
        body_state,
        hand_state,
        neck_state,
        HandCalibration.load(),
    )

    assert policy_state.shape == (3, 43)
    np.testing.assert_array_equal(policy_state[:, :29], body_state[:, :29])
    np.testing.assert_allclose(policy_state[:, 29:41], [[0.0] * 12, [0.5] * 12, [1.0] * 12])
    np.testing.assert_array_equal(policy_state[:, 41:43], neck_state)


def test_planar_root_is_chunk_wise_and_reconstructs_absolute_reference_pose() -> None:
    actions = np.zeros((3, 50), dtype=np.float32)
    actions[:, :3] = [[4.0, -2.0, 0.8], [5.0, -2.0, 0.9], [7.0, -2.0, 1.0]]
    actions[:, 3] = 1.0
    actions[:, 36:48] = 0.5

    model_actions = reference_actions_to_model_actions(actions)
    reconstructed = model_actions_to_reference_actions(model_actions, actions[0, :7])

    assert model_actions.shape == (3, 52)
    np.testing.assert_allclose(
        model_actions[0, :9],
        [0, 0, 0.8, 1, 0, 0, 0, 1, 0],
    )
    np.testing.assert_allclose(model_actions[:, 0], [0.0, 1.0, 3.0])
    np.testing.assert_allclose(model_actions[:, 2], [0.8, 0.9, 1.0])
    np.testing.assert_array_equal(model_actions[:, 9:], actions[:, 7:])
    np.testing.assert_allclose(reconstructed, actions, atol=1e-6)


def test_planar_root_is_xy_yaw_invariant_and_keeps_absolute_height() -> None:
    actions = np.zeros((3, 50), dtype=np.float32)
    actions[:, :3] = [[0.2, -0.3, 0.8], [0.4, -0.1, 0.9], [0.8, 0.2, 1.0]]
    actions[:, 3:7] = np.stack([_yaw_quaternion(yaw) for yaw in (0.2, 0.4, 0.7)])
    actions[:, 36:48] = 0.5
    transformed = actions.copy()
    global_yaw = 1.1
    cosine, sine = np.cos(global_yaw), np.sin(global_yaw)
    transformed[:, 0] = cosine * actions[:, 0] - sine * actions[:, 1] + 10.0
    transformed[:, 1] = sine * actions[:, 0] + cosine * actions[:, 1] - 4.0
    transformed[:, 2] += 2.0
    transformed[:, 3:7] = np.stack(
        [_yaw_quaternion(global_yaw + yaw) for yaw in (0.2, 0.4, 0.7)]
    )

    original_model_actions = reference_actions_to_model_actions(actions)
    transformed_model_actions = reference_actions_to_model_actions(transformed)

    np.testing.assert_allclose(
        transformed_model_actions[:, :2],
        original_model_actions[:, :2],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        transformed_model_actions[:, 3:],
        original_model_actions[:, 3:],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        transformed_model_actions[:, 2],
        original_model_actions[:, 2] + 2.0,
    )


def test_absolute_height_does_not_follow_source_anchor_height() -> None:
    actions = np.zeros((3, 50), dtype=np.float32)
    actions[:, :3] = [[0.0, 0.0, 0.78], [0.1, 0.0, 0.79], [0.2, 0.1, 0.8]]
    actions[:, 3] = 1.0
    actions[:, 36:48] = 0.5
    model_actions = reference_actions_to_model_actions(actions)
    lowered_anchor = actions[0, :7].copy()
    lowered_anchor[2] = 0.55

    reconstructed = model_actions_to_reference_actions(model_actions, lowered_anchor)

    np.testing.assert_allclose(reconstructed[:, 2], actions[:, 2])
    np.testing.assert_allclose(reconstructed[:, :2], actions[:, :2])


def test_rotation_6d_round_trip_is_invariant_to_quaternion_sign() -> None:
    actions = np.zeros((3, 50), dtype=np.float32)
    actions[:, :3] = [[0.1, -0.2, 0.8], [0.4, 0.0, 0.9], [0.7, 0.3, 1.0]]
    actions[:, 3:7] = np.stack(
        (
            _axis_angle_quaternion([1.0, 2.0, 3.0], 0.7),
            _axis_angle_quaternion([0.3, -0.2, 1.0], 1.1),
            _axis_angle_quaternion([-0.5, 1.0, 0.2], 1.7),
        )
    )
    actions[:, 36:48] = 0.5
    sign_flipped = actions.copy()
    sign_flipped[1, 3:7] *= -1.0

    model_actions = reference_actions_to_model_actions(actions)
    sign_flipped_model_actions = reference_actions_to_model_actions(sign_flipped)
    reconstructed = model_actions_to_reference_actions(model_actions, actions[0, :7])

    np.testing.assert_allclose(sign_flipped_model_actions, model_actions, atol=1e-6)
    np.testing.assert_allclose(reconstructed[:, :3], actions[:, :3], atol=1e-6)
    assert (
        np.max(quaternion_angular_error(reconstructed[:, 3:7], actions[:, 3:7]))
        < 1e-6
    )


def test_hand_action_outside_calibration_range_is_rejected() -> None:
    body, _, hand, neck = _episode()
    local_body, _ = localize_reference_actions(body)
    hand[0, 0] = 251.0
    with pytest.raises(ValueError, match="outside the configured open/close range"):
        encode_canonical_actions(local_body, hand, neck, HandCalibration.load())


def test_near_zero_quaternion_is_rejected() -> None:
    body, _, _, _ = _episode()
    body[1, 3:7] = 0.0
    with pytest.raises(ValueError, match="near-zero norm"):
        localize_reference_actions(body)
