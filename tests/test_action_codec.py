from __future__ import annotations

import numpy as np
import pytest

from lerobot_teleopit.data.action_codec import (
    decode_canonical_actions,
    encode_canonical_actions,
    localize_episode,
    quaternion_angular_error,
)
from lerobot_teleopit.hand_calibration import HandCalibration


def _yaw_quaternion(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)


def _episode() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    yaws = np.array([0.8, 0.9, 1.0], dtype=np.float32)
    body = np.zeros((3, 36), dtype=np.float32)
    body[:, :3] = [[2.0, -3.0, 0.78], [2.1, -2.9, 0.79], [2.2, -2.8, 0.8]]
    body[:, 3:7] = np.stack([_yaw_quaternion(float(yaw)) for yaw in yaws])
    body[1, 3:7] *= -1.0
    body[:, 7:] = np.arange(29, dtype=np.float32) / 100.0

    state = np.zeros((3, 68), dtype=np.float32)
    state[:, 58:62] = np.stack([_yaw_quaternion(float(yaw)) for yaw in yaws])
    state[:, 62:65] = [0.1, 0.2, 0.3]
    state[:, 65:68] = [0.0, 0.0, -1.0]

    calibration = HandCalibration.load()
    opened = np.tile(np.asarray(calibration.open_raw, dtype=np.float32), 2)
    closed = np.tile(np.asarray(calibration.close_raw, dtype=np.float32), 2)
    closure = np.array([[0.0] * 12, [0.5] * 12, [1.0] * 12], dtype=np.float32)
    hand = opened - closure * (opened - closed)
    neck = np.array([[-10.0, 2.0], [5.0, 20.0], [17.5, 35.0]], dtype=np.float32)
    return body, state, hand, neck


def test_episode_round_trip_preserves_physical_actions() -> None:
    body, state, hand, neck = _episode()
    calibration = HandCalibration.load()

    local_body, local_state, anchor = localize_episode(body, state)
    canonical = encode_canonical_actions(local_body, hand, neck, calibration)
    decoded_body, decoded_hand, decoded_neck = decode_canonical_actions(
        canonical, anchor, calibration
    )

    assert canonical.shape == (3, 50)
    assert canonical.dtype == np.float32
    np.testing.assert_allclose(local_body[0, :2], 0.0, atol=1e-6)
    np.testing.assert_allclose(local_body[0, 3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(local_state[0, 58:62], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(decoded_body[:, :3], body[:, :3], atol=2e-6)
    np.testing.assert_allclose(decoded_body[:, 7:], body[:, 7:], atol=1e-6)
    np.testing.assert_allclose(decoded_hand, hand, atol=2e-5)
    np.testing.assert_allclose(decoded_neck, neck, atol=1e-6)
    assert np.max(quaternion_angular_error(decoded_body[:, 3:7], body[:, 3:7])) < 1e-6
    assert np.all(np.sum(canonical[:-1, 3:7] * canonical[1:, 3:7], axis=1) > 0.0)


def test_hand_outside_calibration_range_is_rejected() -> None:
    body, state, hand, neck = _episode()
    local_body, _, _ = localize_episode(body, state)
    hand[0, 0] = 251.0
    with pytest.raises(ValueError, match="outside the configured open/close range"):
        encode_canonical_actions(local_body, hand, neck, HandCalibration.load())


def test_near_zero_quaternion_is_rejected() -> None:
    body, state, _, _ = _episode()
    body[1, 3:7] = 0.0
    with pytest.raises(ValueError, match="near-zero norm"):
        localize_episode(body, state)
