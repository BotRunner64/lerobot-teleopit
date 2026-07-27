"""Synchronous REP server with strict protocol/session validation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lerobot_teleopit.data.action_codec import validate_canonical_actions
from lerobot_teleopit.policy.base import (
    ACTION_DIM,
    ACTION_SCHEMA,
    DATASET_FPS,
    MAX_ACTION_HORIZON,
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA,
    Observation,
    Policy,
    PolicyDescription,
    PolicyError,
)
from lerobot_teleopit.policy.replay_policy import ReplayPolicy
from lerobot_teleopit.server.messages import (
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    parse_envelope,
    parse_observation,
    parse_reset,
    require_empty_data,
)
from lerobot_teleopit.server.recorder import PolicyRecorder
from lerobot_teleopit.server.serializer import (
    ProtocolError,
    encode_float32_array,
    pack_message,
    unpack_message,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class _RequestContext:
    received_wall_time_ns: int
    received_monotonic_ns: int
    observation: Observation | None = None


class PolicyService:
    """Pure request/reply handler; transport loops are deliberately kept outside."""

    def __init__(self, policy: Policy, *, recorder: PolicyRecorder | None = None) -> None:
        self.policy = policy
        self.description = policy.describe()
        self._validate_description(self.description)
        self.recorder = recorder
        self._active_session_id: str | None = None
        self._active_task: str | None = None
        self._last_sequence_id = -1
        self._last_action_quaternion: np.ndarray | None = None

    def handle(self, payload: bytes) -> bytes:
        endpoint = "unknown"
        context = _RequestContext(
            received_wall_time_ns=time.time_ns(),
            received_monotonic_ns=time.monotonic_ns(),
        )
        try:
            message = unpack_message(payload, max_bytes=MAX_REQUEST_BYTES)
            envelope = parse_envelope(message)
            endpoint = envelope.endpoint
            data = self._dispatch(endpoint, envelope.data, context=context)
            reply = self._success(endpoint, data)
        except ProtocolError as exc:
            self._record_error(endpoint, exc.code, exc.message, context)
            reply = self._error(endpoint, exc.code, exc.message)
        except PolicyError as exc:
            message = str(exc)
            self._record_error(endpoint, "policy_error", message, context)
            reply = self._error(endpoint, "policy_error", message)
        except Exception:
            LOGGER.exception("Unhandled policy service failure for endpoint=%s", endpoint)
            message = "The host policy service failed"
            self._record_error(endpoint, "internal_error", message, context)
            reply = self._error(endpoint, "internal_error", message)
        return pack_message(reply, max_bytes=MAX_RESPONSE_BYTES)

    def _dispatch(
        self,
        endpoint: str,
        data: dict[str, Any],
        *,
        context: _RequestContext,
    ) -> dict[str, Any]:
        if endpoint == "ping":
            require_empty_data(data, endpoint=endpoint)
            return {"ready": self.description.ready}
        if endpoint == "describe":
            require_empty_data(data, endpoint=endpoint)
            return self.description.to_dict()
        if endpoint == "reset":
            session_id, task = parse_reset(data)
            self.policy.reset(session_id, task)
            self._active_session_id = session_id
            self._active_task = task
            self._last_sequence_id = -1
            self._last_action_quaternion = None
            self._start_recording_session(session_id, task)
            return {"session_id": session_id, "reset": True}
        if endpoint == "get_action":
            observation = parse_observation(data)
            context.observation = observation
            if self._active_session_id is None:
                raise ProtocolError("session_required", "reset must establish a session first")
            if observation.session_id != self._active_session_id:
                raise ProtocolError(
                    "session_mismatch",
                    f"active session is {self._active_session_id!r}, "
                    f"got {observation.session_id!r}",
                )
            if observation.task != self._active_task:
                raise ProtocolError(
                    "task_mismatch",
                    f"active task is {self._active_task!r}, got {observation.task!r}",
                )
            if observation.sequence_id <= self._last_sequence_id:
                raise ProtocolError(
                    "stale_sequence",
                    f"sequence_id must be greater than {self._last_sequence_id}, "
                    f"got {observation.sequence_id}",
                )
            started = time.perf_counter()
            chunk = self.policy.get_action(observation)
            inference_ms = (time.perf_counter() - started) * 1000.0
            actions = self._validate_action_chunk(chunk.actions)
            completed_monotonic_ns = time.monotonic_ns()
            self._last_sequence_id = observation.sequence_id
            self._record_action(
                observation,
                actions,
                inference_ms=inference_ms,
                context=context,
                completed_monotonic_ns=completed_monotonic_ns,
            )
            LOGGER.info(
                "get_action session=%s sequence=%d inference_ms=%.3f horizon=%d",
                observation.session_id,
                observation.sequence_id,
                inference_ms,
                len(actions),
            )
            return {
                "session_id": observation.session_id,
                "source_sequence_id": observation.sequence_id,
                "source_onboard_monotonic_timestamp_ns": observation.onboard_monotonic_timestamp_ns,
                "action_fps": self.description.dataset_fps,
                "actions": encode_float32_array(actions),
                "policy_id": self.description.policy_id,
                "server_inference_ms": float(inference_ms),
            }
        raise ProtocolError("unknown_endpoint", f"Unsupported endpoint {endpoint!r}")

    def close(self) -> None:
        if self.recorder is None:
            return
        try:
            self.recorder.close()
        except Exception:
            LOGGER.exception("Failed to close policy diagnostic recorder")

    def _start_recording_session(self, session_id: str, task: str) -> None:
        if self.recorder is None:
            return
        try:
            self.recorder.start_session(session_id, task)
        except Exception:
            LOGGER.exception("Failed to start policy diagnostic recording session")

    def _record_action(
        self,
        observation: Observation,
        actions: np.ndarray,
        *,
        inference_ms: float,
        context: _RequestContext,
        completed_monotonic_ns: int,
    ) -> None:
        if self.recorder is None:
            return
        try:
            self.recorder.record_action(
                observation,
                actions,
                inference_ms=inference_ms,
                received_wall_time_ns=context.received_wall_time_ns,
                received_monotonic_ns=context.received_monotonic_ns,
                completed_monotonic_ns=completed_monotonic_ns,
            )
        except Exception:
            LOGGER.exception("Failed to enqueue policy diagnostic action record")

    def _record_error(
        self,
        endpoint: str,
        code: str,
        message: str,
        context: _RequestContext,
    ) -> None:
        if self.recorder is None:
            return
        try:
            self.recorder.record_error(
                endpoint=endpoint,
                code=code,
                message=message,
                observation=context.observation,
                received_wall_time_ns=context.received_wall_time_ns,
                received_monotonic_ns=context.received_monotonic_ns,
            )
        except Exception:
            LOGGER.exception("Failed to enqueue policy diagnostic error record")

    def _validate_action_chunk(self, values: object) -> np.ndarray:
        try:
            actions = validate_canonical_actions(values)
        except ValueError as exc:
            raise ProtocolError("invalid_policy_output", str(exc)) from exc
        if not 1 <= len(actions) <= self.description.max_action_horizon:
            raise ProtocolError(
                "invalid_policy_output",
                "Policy action horizon must be in "
                f"[1, {self.description.max_action_horizon}], got {len(actions)}",
            )
        if self._last_action_quaternion is not None:
            if float(np.dot(self._last_action_quaternion, actions[0, 3:7])) < 0.0:
                actions[:, 3:7] *= -1.0
        self._last_action_quaternion = actions[-1, 3:7].copy()
        return np.ascontiguousarray(actions, dtype=np.float32)

    def _validate_description(self, description: PolicyDescription) -> None:
        expected = {
            "observation_schema": OBSERVATION_SCHEMA,
            "observation_dim": OBSERVATION_DIM,
            "action_schema": ACTION_SCHEMA,
            "action_dim": ACTION_DIM,
            "dataset_fps": DATASET_FPS,
        }
        for field, expected_value in expected.items():
            actual = getattr(description, field)
            if actual != expected_value:
                raise ValueError(
                    f"Policy {field} mismatch: expected {expected_value!r}, got {actual!r}"
                )
        if not description.policy_id or not description.policy_type:
            raise ValueError("Policy type and id must be non-empty")
        if not 1 <= description.max_action_horizon <= MAX_ACTION_HORIZON:
            raise ValueError(
                "Policy max_action_horizon must be within the protocol limit "
                f"{MAX_ACTION_HORIZON}"
            )

    def _success(self, endpoint: str, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "endpoint": endpoint,
            "ok": True,
            "data": data,
        }

    def _error(self, endpoint: str, code: str, message: str) -> dict[str, Any]:
        return {
            "endpoint": endpoint,
            "ok": False,
            "error": {"code": code, "message": message},
        }


class PolicyServer:
    def __init__(self, service: PolicyService, *, bind: str) -> None:
        if not bind.startswith("tcp://"):
            raise ValueError("PolicyServer bind must be a tcp:// endpoint")
        self.service = service
        self.bind = bind

    def run(self) -> None:
        context = None
        socket = None
        try:
            try:
                import zmq
            except ImportError as exc:
                raise RuntimeError(
                    "PolicyServer requires pyzmq; install the project dependencies"
                ) from exc
            context = zmq.Context()
            socket = context.socket(zmq.REP)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.RCVHWM, 1)
            socket.setsockopt(zmq.SNDHWM, 1)
            socket.setsockopt(zmq.MAXMSGSIZE, MAX_REQUEST_BYTES)
            socket.bind(self.bind)
            LOGGER.info("Policy server listening on %s", self.bind)
            try:
                while True:
                    request = socket.recv()
                    socket.send(self.service.handle(request))
            except KeyboardInterrupt:
                LOGGER.info("Policy server stopped")
        finally:
            if socket is not None:
                socket.close()
            if context is not None:
                context.term()
            self.service.close()


def validate_server_options(
    *,
    backend: str,
    dataset_root: str | Path | None,
    repo_id: str | None,
    checkpoint: str | Path | None,
) -> None:
    if backend == "replay":
        if dataset_root is None or repo_id is None:
            raise ValueError("replay backend requires --dataset-root and --repo-id")
        return
    if backend != "lerobot":
        raise ValueError(f"Unsupported policy backend: {backend}")
    if checkpoint is None:
        raise ValueError("lerobot backend requires --checkpoint")


def serve_policy(
    *,
    backend: str,
    bind: str,
    dataset_root: str | Path | None = None,
    repo_id: str | None = None,
    episode: int = 0,
    start_frame: int = 0,
    chunk_size: int = 15,
    checkpoint: str | Path | None = None,
    device: str = "cuda",
    act_temporal_ensemble_coeff: float | None = 0.01,
    groot_rtc_execution_horizon: int | None = None,
    groot_rtc_ramp_rate: float | None = None,
    record_dir: str | Path | None = None,
) -> None:
    validate_server_options(
        backend=backend,
        dataset_root=dataset_root,
        repo_id=repo_id,
        checkpoint=checkpoint,
    )
    if backend != "lerobot" and (
        groot_rtc_execution_horizon is not None or groot_rtc_ramp_rate is not None
    ):
        raise ValueError("GR00T RTC options require the lerobot backend")
    if backend == "replay":
        policy: Policy = ReplayPolicy.from_lerobot(
            repo_id=repo_id,
            root=dataset_root,
            episode_index=episode,
            start_frame=start_frame,
            chunk_size=chunk_size,
        )
    else:
        from lerobot_teleopit.policy.lerobot_policy import LeRobotPolicy

        policy = LeRobotPolicy(
            checkpoint,
            device=device,
            act_temporal_ensemble_coeff=act_temporal_ensemble_coeff,
            groot_rtc_execution_horizon=groot_rtc_execution_horizon,
            groot_rtc_ramp_rate=groot_rtc_ramp_rate,
        )

    recorder = None
    if record_dir is not None:
        policy_description = policy.describe()
        dataset_path = None if dataset_root is None else Path(dataset_root).expanduser().resolve()
        checkpoint_path = (
            None if checkpoint is None else Path(checkpoint).expanduser().resolve()
        )
        recorder = PolicyRecorder(
            record_dir,
            policy_description,
            runtime_config={
                "backend": backend,
                "dataset_root": None if dataset_path is None else str(dataset_path),
                "repo_id": repo_id,
                "episode": episode,
                "start_frame": start_frame,
                "chunk_size": chunk_size,
                "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
                "device": device,
                "act_temporal_ensemble_coeff": (
                    act_temporal_ensemble_coeff
                    if policy_description.policy_type == "act"
                    else None
                ),
                "groot_rtc_execution_horizon": (
                    groot_rtc_execution_horizon
                    if policy_description.policy_type == "groot"
                    else None
                ),
                "groot_rtc_ramp_rate": (
                    groot_rtc_ramp_rate
                    if policy_description.policy_type == "groot"
                    else None
                ),
                "bind": bind,
            },
        )
    try:
        service = PolicyService(policy, recorder=recorder)
    except Exception:
        if recorder is not None:
            recorder.close()
        raise
    try:
        server = PolicyServer(service, bind=bind)
    except Exception:
        service.close()
        raise
    server.run()
