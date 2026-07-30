from __future__ import annotations

import json

import numpy as np

from lerobot_teleopit.policy.replay_policy import ReplayPolicy
from lerobot_teleopit.server.messages import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES
from lerobot_teleopit.server.policy_server import PolicyService
from lerobot_teleopit.server.recorder import RECORDING_FORMAT, RECORDING_VERSION, PolicyRecorder
from lerobot_teleopit.server.serializer import (
    decode_float32_array,
    encode_float32_array,
    pack_message,
    unpack_message,
)
from scripts.run_policy_server import build_parser


def _request(endpoint: str, data: dict[str, object]) -> bytes:
    return pack_message(
        {"endpoint": endpoint, "data": data},
        max_bytes=MAX_REQUEST_BYTES,
    )


def _reply(service: PolicyService, endpoint: str, data: dict[str, object]) -> dict[str, object]:
    return unpack_message(
        service.handle(_request(endpoint, data)),
        max_bytes=MAX_RESPONSE_BYTES,
    )


def _observation(
    sequence_id: int,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, bytes]:
    body_joint_positions = np.linspace(-0.2, 0.2, 29, dtype=np.float32)
    dex_state = np.full(12, 250.0, dtype=np.float32)
    neck_state = np.array([10.0, 20.0], dtype=np.float32)
    state = np.concatenate(
        (body_joint_positions, np.zeros(12, dtype=np.float32), neck_state)
    )
    source_reference_root_pose = np.array(
        [1.0, 2.0, 0.78, 1.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    jpeg = b"\xff\xd8diagnostic-frame\xff\xd9"
    return (
        {
            "session_id": "session/with unsafe chars",
            "sequence_id": sequence_id,
            "onboard_monotonic_timestamp_ns": 987_654_321 + sequence_id,
            "task": "raise hand",
            "image_encoding": "jpeg",
            "image": jpeg,
            "body_joint_positions": encode_float32_array(body_joint_positions),
            "dex_state": encode_float32_array(dex_state),
            "neck_state": encode_float32_array(neck_state),
            "source_reference_root_pose": encode_float32_array(
                source_reference_root_pose
            ),
        },
        state,
        source_reference_root_pose,
        jpeg,
    )


def test_recorder_saves_exact_inputs_final_response_and_errors(tmp_path) -> None:
    policy_actions = np.zeros((2, 50), dtype=np.float32)
    policy_actions[:, 2] = 0.78
    policy_actions[:, 3] = 1.0
    policy_actions[:, 22] = [0.1, 0.3]
    policy = ReplayPolicy(policy_actions, chunk_size=2)
    recorder = PolicyRecorder(
        tmp_path / "recordings",
        policy.describe(),
        runtime_config={"device": "cuda"},
    )
    service = PolicyService(policy, recorder=recorder)

    reset = _reply(
        service,
        "reset",
        {"session_id": "session/with unsafe chars", "task": "raise hand"},
    )
    assert reset["ok"] is True
    observation, expected_state, expected_anchor, expected_jpeg = _observation(4)
    response = _reply(service, "get_action", observation)
    assert response["ok"] is True
    response_data = response["data"]
    assert isinstance(response_data, dict)
    response_actions = decode_float32_array(
        response_data["actions"],
        name="actions",
        expected_shape=(2, 50),
    )

    failed_observation, _, _, _ = _observation(5)
    failure = _reply(service, "get_action", failed_observation)
    assert failure["ok"] is False
    assert failure["error"]["code"] == "policy_error"  # type: ignore[index]
    service.close()

    run_dir = recorder.run_dir
    assert run_dir.parent == (tmp_path / "recordings").resolve()
    server_metadata = json.loads((run_dir / "server.json").read_text(encoding="utf-8"))
    assert server_metadata["format"] == RECORDING_FORMAT
    assert server_metadata["version"] == RECORDING_VERSION
    assert server_metadata["policy"]["dataset_fps"] == 30
    assert server_metadata["runtime_config"]["device"] == "cuda"

    session_dirs = list((run_dir / "sessions").iterdir())
    assert len(session_dirs) == 1
    assert session_dirs[0].name == "0000_session_with_unsafe_chars"
    session_metadata = json.loads(
        (session_dirs[0] / "session.json").read_text(encoding="utf-8")
    )
    assert session_metadata["session_id"] == "session/with unsafe chars"
    assert session_metadata["task"] == "raise hand"

    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event"] for event in events] == [
        "server_start",
        "reset",
        "get_action",
        "get_action_error",
        "server_stop",
    ]
    action_event = events[2]
    assert action_event["sequence_id"] == 4
    assert action_event["horizon"] == 2
    assert action_event["arm_first_last_l2"] > 0.0
    assert action_event["request_file"].startswith("sessions/")
    error_event = events[3]
    assert error_event["error_code"] == "policy_error"
    assert error_event["request_file"].endswith("_error.npz")
    assert events[-1]["dropped_records"] == 0

    with np.load(run_dir / action_event["request_file"], allow_pickle=False) as record:
        np.testing.assert_array_equal(record["jpeg_image"], np.frombuffer(expected_jpeg, np.uint8))
        np.testing.assert_array_equal(record["state"], expected_state)
        np.testing.assert_array_equal(
            record["source_reference_root_pose"], expected_anchor
        )
        np.testing.assert_array_equal(record["actions"], response_actions)
        assert int(record["sequence_id"]) == 4
        assert int(record["source_onboard_monotonic_timestamp_ns"]) == 987_654_325
        assert float(record["inference_ms"]) >= 0.0

    with np.load(run_dir / error_event["request_file"], allow_pickle=False) as record:
        assert record["actions"].shape == (0, 50)


def test_record_dir_cli_is_optional() -> None:
    without_recording = build_parser().parse_args([])
    assert without_recording.record_dir is None
    with_recording = build_parser().parse_args(["--record-dir", "outputs/diagnostics"])
    assert str(with_recording.record_dir) == "outputs/diagnostics"
