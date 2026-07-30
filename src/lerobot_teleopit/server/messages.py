"""Request validation for the Teleopit policy protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from lerobot_teleopit.data.action_codec import build_policy_state
from lerobot_teleopit.hand_calibration import HandCalibration
from lerobot_teleopit.policy.base import Observation
from lerobot_teleopit.server.serializer import ProtocolError, decode_float32_array

ENDPOINTS = frozenset({"ping", "describe", "reset", "get_action"})
MAX_REQUEST_BYTES = 2_097_152
MAX_RESPONSE_BYTES = 262_144
MAX_IMAGE_BYTES = 1_572_864
MAX_TASK_UTF8_BYTES = 1_024
MAX_SESSION_ID_UTF8_BYTES = 128
_HAND_CALIBRATION = HandCalibration.load()


@dataclass(frozen=True)
class RequestEnvelope:
    endpoint: str
    data: dict[str, Any]


def parse_envelope(message: object) -> RequestEnvelope:
    if not isinstance(message, Mapping):
        raise ProtocolError("invalid_message", "Request must be a map")
    required = {"endpoint", "data"}
    if set(message) != required:
        raise ProtocolError(
            "invalid_message",
            f"Request fields must be exactly {sorted(required)}, got {sorted(map(str, message))}",
        )
    endpoint = message["endpoint"]
    if not isinstance(endpoint, str) or endpoint not in ENDPOINTS:
        raise ProtocolError("unknown_endpoint", f"Unsupported endpoint {endpoint!r}")
    data = message["data"]
    if not isinstance(data, dict):
        raise ProtocolError("invalid_message", "Request data must be a map")
    return RequestEnvelope(endpoint=endpoint, data=data)


def require_empty_data(data: dict[str, Any], *, endpoint: str) -> None:
    if data:
        raise ProtocolError("invalid_request", f"{endpoint} data must be empty")


def parse_reset(data: dict[str, Any]) -> tuple[str, str]:
    _require_exact_fields(data, {"session_id", "task"}, endpoint="reset")
    return _session_id(data["session_id"]), _task(data["task"])


def parse_observation(data: dict[str, Any]) -> Observation:
    fields = {
        "session_id",
        "sequence_id",
        "onboard_monotonic_timestamp_ns",
        "task",
        "image_encoding",
        "image",
        "body_joint_positions",
        "dex_state",
        "neck_state",
        "source_reference_root_pose",
    }
    _require_exact_fields(data, fields, endpoint="get_action")
    session_id = _session_id(data["session_id"])
    sequence_id = _nonnegative_int(data["sequence_id"], name="sequence_id")
    timestamp = _nonnegative_int(
        data["onboard_monotonic_timestamp_ns"], name="onboard_monotonic_timestamp_ns"
    )
    task = _task(data["task"])
    if data["image_encoding"] != "jpeg":
        raise ProtocolError("invalid_image", "image_encoding must be 'jpeg'")
    image = data["image"]
    if not isinstance(image, bytes):
        raise ProtocolError("invalid_image", "image must be msgpack binary")
    if not 4 <= len(image) <= MAX_IMAGE_BYTES:
        raise ProtocolError(
            "invalid_image",
            f"JPEG byte length must be in [4, {MAX_IMAGE_BYTES}], got {len(image)}",
        )
    if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
        raise ProtocolError("invalid_image", "image does not have JPEG start/end markers")
    body_joint_positions = decode_float32_array(
        data["body_joint_positions"],
        name="body_joint_positions",
        expected_shape=(29,),
    )
    dex_state = decode_float32_array(data["dex_state"], name="dex_state", expected_shape=(12,))
    neck_state = decode_float32_array(
        data["neck_state"], name="neck_state", expected_shape=(2,)
    )
    source_reference_root_pose = decode_float32_array(
        data["source_reference_root_pose"],
        name="source_reference_root_pose",
        expected_shape=(7,),
    )
    quaternion_norm = float(np.linalg.norm(source_reference_root_pose[3:7]))
    if quaternion_norm < 1e-8:
        raise ProtocolError(
            "invalid_reference_pose",
            "source_reference_root_pose quaternion has a near-zero norm",
        )
    if abs(quaternion_norm - 1.0) > 1e-3:
        raise ProtocolError(
            "invalid_reference_pose",
            "source_reference_root_pose quaternion norm must be near 1, "
            f"got {quaternion_norm:.6g}",
        )
    source_reference_root_pose = source_reference_root_pose.copy()
    source_reference_root_pose[3:7] /= np.float32(quaternion_norm)
    state = build_policy_state(
        body_joint_positions,
        dex_state,
        neck_state,
        _HAND_CALIBRATION,
    )
    return Observation(
        session_id=session_id,
        sequence_id=sequence_id,
        onboard_monotonic_timestamp_ns=timestamp,
        task=task,
        jpeg_image=image,
        state=state,
        source_reference_root_pose=source_reference_root_pose,
    )


def _require_exact_fields(data: Mapping[str, Any], expected: set[str], *, endpoint: str) -> None:
    if set(data) != expected:
        raise ProtocolError(
            "invalid_request",
            f"{endpoint} fields must be exactly {sorted(expected)}, got {sorted(map(str, data))}",
        )


def _session_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ProtocolError("invalid_session", "session_id must be a non-empty string")
    if len(value.encode("utf-8")) > MAX_SESSION_ID_UTF8_BYTES:
        raise ProtocolError("invalid_session", "session_id exceeds the configured UTF-8 byte limit")
    return value


def _task(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError("invalid_task", "task must be a non-empty string")
    normalized = value.strip()
    if len(normalized.encode("utf-8")) > MAX_TASK_UTF8_BYTES:
        raise ProtocolError("invalid_task", "task exceeds the configured UTF-8 byte limit")
    return normalized


def _nonnegative_int(value: object, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > 2**63 - 1:
        raise ProtocolError("invalid_request", f"{name} must be an int64 in [0, 2^63-1]")
    return value
