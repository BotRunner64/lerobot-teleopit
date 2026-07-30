from __future__ import annotations

import msgpack
import numpy as np
import pytest

from lerobot_teleopit.policy.base import MAX_ACTION_HORIZON
from lerobot_teleopit.policy.replay_policy import ReplayPolicy
from lerobot_teleopit.server.messages import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES
from lerobot_teleopit.server.policy_server import PolicyService
from lerobot_teleopit.server.serializer import (
    decode_float32_array,
    encode_float32_array,
    pack_message,
    unpack_message,
)
from scripts.run_policy_server import build_parser, validate_backend_args


def _actions(frames: int = 3) -> np.ndarray:
    actions = np.zeros((frames, 50), dtype=np.float32)
    actions[:, 2] = 0.78
    actions[:, 3] = 1.0
    actions[:, 36:48] = 0.5
    actions[:, 48:50] = [10.0, 20.0]
    return actions


def _request(endpoint: str, data: dict[str, object]) -> bytes:
    return pack_message(
        {
            "endpoint": endpoint,
            "data": data,
        },
        max_bytes=MAX_REQUEST_BYTES,
    )


def _reply(service: PolicyService, request: bytes) -> dict[str, object]:
    return unpack_message(service.handle(request), max_bytes=MAX_RESPONSE_BYTES)


def _observation(
    sequence: int, *, session: str = "session-1", task: str = "pick"
) -> dict[str, object]:
    body_joint_positions = np.linspace(-0.2, 0.2, 29, dtype=np.float32)
    dex_state = np.full(12, 250.0, dtype=np.float32)
    neck_state = np.array([5.0, 10.0], dtype=np.float32)
    source_reference_root_pose = np.array(
        [1.0, 2.0, 0.78, 1.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    return {
        "session_id": session,
        "sequence_id": sequence,
        "onboard_monotonic_timestamp_ns": 123_000_000 + sequence,
        "task": task,
        "image_encoding": "jpeg",
        "image": b"\xff\xd8test\xff\xd9",
        "body_joint_positions": encode_float32_array(body_joint_positions),
        "dex_state": encode_float32_array(dex_state),
        "neck_state": encode_float32_array(neck_state),
        "source_reference_root_pose": encode_float32_array(
            source_reference_root_pose
        ),
    }


def test_describe_reset_and_replay_tail() -> None:
    service = PolicyService(ReplayPolicy(_actions(), chunk_size=2))

    describe = _reply(service, _request("describe", {}))
    assert describe["ok"] is True
    assert set(describe) == {"endpoint", "ok", "data"}
    describe_data = describe["data"]
    assert isinstance(describe_data, dict)
    assert set(describe_data) == {
        "observation_schema",
        "observation_dim",
        "action_schema",
        "action_dim",
        "dataset_fps",
        "max_action_horizon",
        "policy_type",
        "policy_id",
        "ready",
    }
    assert describe_data["action_dim"] == 50
    assert describe_data["observation_dim"] == 43
    assert (
        describe_data["observation_schema"]
        == "teleopit-g1-joint-pos-dex-neck-state"
    )
    assert describe_data["max_action_horizon"] == 2

    reset = _reply(
        service,
        _request("reset", {"session_id": "session-1", "task": "pick"}),
    )
    assert reset["ok"] is True

    first = _reply(service, _request("get_action", _observation(0)))
    second = _reply(service, _request("get_action", _observation(1)))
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

    exhausted = _reply(service, _request("get_action", _observation(2)))
    assert exhausted["ok"] is False
    assert exhausted["error"]["code"] == "policy_error"  # type: ignore[index]


def test_protocol_accepts_fifty_frame_action_horizon() -> None:
    service = PolicyService(
        ReplayPolicy(_actions(MAX_ACTION_HORIZON), chunk_size=MAX_ACTION_HORIZON)
    )
    description = _reply(service, _request("describe", {}))["data"]
    assert description["max_action_horizon"] == 50  # type: ignore[index]

    _reply(service, _request("reset", {"session_id": "session-1", "task": "pick"}))
    response = _reply(service, _request("get_action", _observation(0)))
    actions = decode_float32_array(
        response["data"]["actions"],  # type: ignore[index]
        name="actions",
        expected_shape=(50, 50),
    )
    assert actions.shape == (50, 50)


def test_requires_reset_and_monotonic_sequence() -> None:
    service = PolicyService(ReplayPolicy(_actions(5), chunk_size=1))
    before_reset = _reply(service, _request("get_action", _observation(0)))
    assert before_reset["error"]["code"] == "session_required"  # type: ignore[index]

    _reply(service, _request("reset", {"session_id": "session-1", "task": "pick"}))
    assert _reply(service, _request("get_action", _observation(4)))["ok"] is True
    stale = _reply(service, _request("get_action", _observation(4)))
    assert stale["error"]["code"] == "stale_sequence"  # type: ignore[index]


def test_old_monolithic_state_request_is_rejected() -> None:
    service = PolicyService(ReplayPolicy(_actions(2), chunk_size=1))
    _reply(service, _request("reset", {"session_id": "session-1", "task": "pick"}))
    observation = _observation(0)
    for field in (
        "body_joint_positions",
        "dex_state",
        "neck_state",
        "source_reference_root_pose",
    ):
        del observation[field]
    observation["state"] = encode_float32_array(np.zeros(68, dtype=np.float32))

    reply = _reply(service, _request("get_action", observation))

    assert reply["ok"] is False
    assert reply["error"]["code"] == "invalid_request"  # type: ignore[index]


def test_source_reference_pose_requires_unit_quaternion() -> None:
    service = PolicyService(ReplayPolicy(_actions(2), chunk_size=1))
    _reply(service, _request("reset", {"session_id": "session-1", "task": "pick"}))
    observation = _observation(0)
    invalid_anchor = np.zeros(7, dtype=np.float32)
    observation["source_reference_root_pose"] = encode_float32_array(invalid_anchor)

    reply = _reply(service, _request("get_action", observation))

    assert reply["ok"] is False
    assert reply["error"]["code"] == "invalid_reference_pose"  # type: ignore[index]


def test_envelope_rejects_extra_metadata() -> None:
    service = PolicyService(ReplayPolicy(_actions()))
    payload = msgpack.packb(
        {
            "unexpected": True,
            "endpoint": "ping",
            "data": {},
        },
        use_bin_type=True,
    )
    reply = _reply(service, payload)
    assert reply["ok"] is False
    assert reply["error"]["code"] == "invalid_message"  # type: ignore[index]


def test_malformed_msgpack_does_not_escape_handler() -> None:
    service = PolicyService(ReplayPolicy(_actions()))
    reply = _reply(service, b"not msgpack")
    assert reply["ok"] is False
    assert reply["error"]["code"] == "invalid_msgpack"  # type: ignore[index]


def test_server_cli_uses_one_lerobot_backend() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--backend",
            "lerobot",
            "--checkpoint",
            "model",
        ]
    )
    assert args.backend == "lerobot"
    assert str(args.checkpoint) == "model"
    validate_backend_args(parser, args)

    with pytest.raises(SystemExit):
        parser.parse_args(["--execution-horizon", "15"])

    with pytest.raises(SystemExit):
        parser.parse_args(["--groot-rtc-execution-horizon", "8"])

    with pytest.raises(SystemExit):
        parser.parse_args(["--no-act-temporal-ensemble"])

    with pytest.raises(SystemExit):
        build_parser().parse_args(["--backend", "act"])
