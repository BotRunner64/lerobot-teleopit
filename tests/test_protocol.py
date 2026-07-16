from __future__ import annotations

import msgpack
import numpy as np

from lerobot_teleopit.contracts import ProtocolSpec
from lerobot_teleopit.policy.replay_policy import ReplayPolicy
from lerobot_teleopit.server.policy_server import PolicyService
from lerobot_teleopit.server.serializer import (
    decode_float32_array,
    encode_float32_array,
    pack_message,
    unpack_message,
)


def _actions(frames: int = 3) -> np.ndarray:
    actions = np.zeros((frames, 50), dtype=np.float32)
    actions[:, 2] = 0.78
    actions[:, 3] = 1.0
    actions[:, 36:48] = 0.5
    actions[:, 48:50] = [10.0, 20.0]
    return actions


def _request(spec: ProtocolSpec, endpoint: str, data: dict[str, object]) -> bytes:
    return pack_message(
        {
            "protocol_version": spec.version,
            "protocol_sha256": spec.sha256,
            "endpoint": endpoint,
            "data": data,
        },
        max_bytes=spec.limits["max_request_bytes"],
    )


def _reply(service: PolicyService, request: bytes) -> dict[str, object]:
    return unpack_message(
        service.handle(request), max_bytes=service.spec.limits["max_response_bytes"]
    )


def _observation(
    sequence: int, *, session: str = "session-1", task: str = "pick"
) -> dict[str, object]:
    state = np.zeros(68, dtype=np.float32)
    state[58] = 1.0
    return {
        "session_id": session,
        "sequence_id": sequence,
        "onboard_monotonic_timestamp_ns": 123_000_000 + sequence,
        "task": task,
        "image_encoding": "jpeg",
        "image": b"\xff\xd8test\xff\xd9",
        "state": encode_float32_array(state),
    }


def test_describe_reset_and_replay_tail() -> None:
    spec = ProtocolSpec.load()
    service = PolicyService(ReplayPolicy(_actions(), chunk_size=2), spec)

    describe = _reply(service, _request(spec, "describe", {}))
    assert describe["ok"] is True
    assert describe["data"]["action_dim"] == 50  # type: ignore[index]
    assert describe["data"]["max_action_horizon"] == 2  # type: ignore[index]

    reset = _reply(
        service,
        _request(spec, "reset", {"session_id": "session-1", "task": "pick"}),
    )
    assert reset["ok"] is True

    first = _reply(service, _request(spec, "get_action", _observation(0)))
    second = _reply(service, _request(spec, "get_action", _observation(1)))
    assert first["ok"] is True
    assert second["ok"] is True
    first_actions = decode_float32_array(
        first["data"]["actions"],
        name="actions",
        expected_shape=(None, 50),  # type: ignore[index]
    )
    second_actions = decode_float32_array(
        second["data"]["actions"],
        name="actions",
        expected_shape=(None, 50),  # type: ignore[index]
    )
    assert first_actions.shape == (2, 50)
    assert second_actions.shape == (1, 50)

    exhausted = _reply(service, _request(spec, "get_action", _observation(2)))
    assert exhausted["ok"] is False
    assert exhausted["error"]["code"] == "policy_error"  # type: ignore[index]


def test_requires_reset_and_monotonic_sequence() -> None:
    spec = ProtocolSpec.load()
    service = PolicyService(ReplayPolicy(_actions(5), chunk_size=1), spec)
    before_reset = _reply(service, _request(spec, "get_action", _observation(0)))
    assert before_reset["error"]["code"] == "session_required"  # type: ignore[index]

    _reply(service, _request(spec, "reset", {"session_id": "session-1", "task": "pick"}))
    assert _reply(service, _request(spec, "get_action", _observation(4)))["ok"] is True
    stale = _reply(service, _request(spec, "get_action", _observation(4)))
    assert stale["error"]["code"] == "stale_sequence"  # type: ignore[index]


def test_protocol_hash_mismatch_returns_error_response() -> None:
    spec = ProtocolSpec.load()
    service = PolicyService(ReplayPolicy(_actions()), spec)
    payload = msgpack.packb(
        {
            "protocol_version": 1,
            "protocol_sha256": "0" * 64,
            "endpoint": "ping",
            "data": {},
        },
        use_bin_type=True,
    )
    reply = _reply(service, payload)
    assert reply["ok"] is False
    assert reply["error"]["code"] == "protocol_mismatch"  # type: ignore[index]


def test_malformed_msgpack_does_not_escape_handler() -> None:
    service = PolicyService(ReplayPolicy(_actions()))
    reply = _reply(service, b"not msgpack")
    assert reply["ok"] is False
    assert reply["error"]["code"] == "invalid_msgpack"  # type: ignore[index]
