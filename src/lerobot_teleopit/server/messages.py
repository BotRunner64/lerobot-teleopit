"""Request validation for teleopit-policy protocol v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from lerobot_teleopit.contracts import ProtocolSpec
from lerobot_teleopit.policy.base import Observation
from lerobot_teleopit.server.serializer import ProtocolError, decode_float32_array


@dataclass(frozen=True)
class RequestEnvelope:
    endpoint: str
    data: dict[str, Any]


def parse_envelope(message: object, spec: ProtocolSpec) -> RequestEnvelope:
    if not isinstance(message, Mapping):
        raise ProtocolError("invalid_message", "Request must be a map")
    required = {"protocol_version", "protocol_sha256", "endpoint", "data"}
    if set(message) != required:
        raise ProtocolError(
            "invalid_message",
            f"Request fields must be exactly {sorted(required)}, got {sorted(map(str, message))}",
        )
    if message["protocol_version"] != spec.version:
        raise ProtocolError(
            "protocol_mismatch",
            f"protocol_version must be {spec.version}, got {message['protocol_version']!r}",
        )
    if message["protocol_sha256"] != spec.sha256:
        raise ProtocolError("protocol_mismatch", "protocol_sha256 does not match the server spec")
    endpoint = message["endpoint"]
    if not isinstance(endpoint, str) or endpoint not in spec.document["endpoints"]:
        raise ProtocolError("unknown_endpoint", f"Unsupported endpoint {endpoint!r}")
    data = message["data"]
    if not isinstance(data, dict):
        raise ProtocolError("invalid_message", "Request data must be a map")
    return RequestEnvelope(endpoint=endpoint, data=data)


def require_empty_data(data: dict[str, Any], *, endpoint: str) -> None:
    if data:
        raise ProtocolError("invalid_request", f"{endpoint} data must be empty")


def parse_reset(data: dict[str, Any], spec: ProtocolSpec) -> tuple[str, str]:
    _require_exact_fields(data, {"session_id", "task"}, endpoint="reset")
    return _session_id(data["session_id"], spec), _task(data["task"], spec)


def parse_observation(data: dict[str, Any], spec: ProtocolSpec) -> Observation:
    fields = {
        "session_id",
        "sequence_id",
        "onboard_monotonic_timestamp_ns",
        "task",
        "image_encoding",
        "image",
        "state",
    }
    _require_exact_fields(data, fields, endpoint="get_action")
    session_id = _session_id(data["session_id"], spec)
    sequence_id = _nonnegative_int(data["sequence_id"], name="sequence_id")
    timestamp = _nonnegative_int(
        data["onboard_monotonic_timestamp_ns"], name="onboard_monotonic_timestamp_ns"
    )
    task = _task(data["task"], spec)
    if data["image_encoding"] != "jpeg":
        raise ProtocolError("invalid_image", "image_encoding must be 'jpeg'")
    image = data["image"]
    if not isinstance(image, bytes):
        raise ProtocolError("invalid_image", "image must be msgpack binary")
    if not 4 <= len(image) <= spec.limits["max_image_bytes"]:
        raise ProtocolError(
            "invalid_image",
            f"JPEG byte length must be in [4, {spec.limits['max_image_bytes']}], got {len(image)}",
        )
    if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
        raise ProtocolError("invalid_image", "image does not have JPEG start/end markers")
    state = decode_float32_array(data["state"], name="state", expected_shape=(68,))
    quaternion_norm = float(np.linalg.norm(state[58:62]))
    if quaternion_norm < 1e-8:
        raise ProtocolError("invalid_state", "state base quaternion has a near-zero norm")
    if abs(quaternion_norm - 1.0) > 1e-3:
        raise ProtocolError(
            "invalid_state", f"state base quaternion norm must be near 1, got {quaternion_norm:.6g}"
        )
    return Observation(
        session_id=session_id,
        sequence_id=sequence_id,
        onboard_monotonic_timestamp_ns=timestamp,
        task=task,
        jpeg_image=image,
        state=state,
    )


def _require_exact_fields(data: Mapping[str, Any], expected: set[str], *, endpoint: str) -> None:
    if set(data) != expected:
        raise ProtocolError(
            "invalid_request",
            f"{endpoint} fields must be exactly {sorted(expected)}, got {sorted(map(str, data))}",
        )


def _session_id(value: object, spec: ProtocolSpec) -> str:
    if not isinstance(value, str) or not value:
        raise ProtocolError("invalid_session", "session_id must be a non-empty string")
    if len(value.encode("utf-8")) > spec.limits["max_session_id_utf8_bytes"]:
        raise ProtocolError("invalid_session", "session_id exceeds the configured UTF-8 byte limit")
    return value


def _task(value: object, spec: ProtocolSpec) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError("invalid_task", "task must be a non-empty string")
    normalized = value.strip()
    if len(normalized.encode("utf-8")) > spec.limits["max_task_utf8_bytes"]:
        raise ProtocolError("invalid_task", "task exceeds the configured UTF-8 byte limit")
    return normalized


def _nonnegative_int(value: object, *, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value > 2**63 - 1:
        raise ProtocolError("invalid_request", f"{name} must be an int64 in [0, 2^63-1]")
    return value
