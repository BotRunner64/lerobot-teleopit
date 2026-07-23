"""Synchronous REP server with strict protocol/session validation."""

from __future__ import annotations

import argparse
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
        if len(actions) > MAX_ACTION_HORIZON:
            raise ProtocolError(
                "invalid_policy_output",
                f"Policy returned {len(actions)} actions, exceeding the protocol limit",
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve ReplayPolicy or a supported LeRobot checkpoint"
    )
    parser.add_argument("--backend", choices=("replay", "lerobot"), default="replay")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--repo-id")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=15)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--execution-horizon",
        type=int,
        help=(
            "required for the lerobot backend; execute this many leading actions "
            "from each model prediction"
        ),
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        help="record exact policy requests and final action chunks under this directory",
    )
    parser.add_argument("--bind", default="tcp://127.0.0.1:5555")
    parser.add_argument("--log-level", default="INFO")
    return parser


def _validate_backend_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    if args.backend == "replay":
        if args.execution_horizon is not None:
            parser.error("--execution-horizon is only valid with --backend lerobot")
        if args.dataset_root is None or args.repo_id is None:
            parser.error("replay backend requires --dataset-root and --repo-id")
        return
    if args.checkpoint is None:
        parser.error("lerobot backend requires --checkpoint")
    if args.execution_horizon is None:
        parser.error("lerobot backend requires --execution-horizon")


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    _validate_backend_args(parser, args)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.backend == "replay":
        policy: Policy = ReplayPolicy.from_lerobot(
            repo_id=args.repo_id,
            root=args.dataset_root,
            episode_index=args.episode,
            start_frame=args.start_frame,
            chunk_size=args.chunk_size,
        )
    else:
        from lerobot_teleopit.policy.lerobot_policy import LeRobotPolicy

        policy = LeRobotPolicy(
            args.checkpoint,
            device=args.device,
            execution_horizon=args.execution_horizon,
        )
    policy_description = policy.describe()
    recorder = None
    if args.record_dir is not None:
        recorder = PolicyRecorder(
            args.record_dir,
            policy_description,
            runtime_config={
                "backend": args.backend,
                "dataset_root": (
                    None if args.dataset_root is None else str(args.dataset_root.resolve())
                ),
                "repo_id": args.repo_id,
                "episode": args.episode,
                "start_frame": args.start_frame,
                "chunk_size": args.chunk_size,
                "checkpoint": (
                    None if args.checkpoint is None else str(args.checkpoint.resolve())
                ),
                "device": args.device,
                "execution_horizon": args.execution_horizon,
                "bind": args.bind,
            },
        )
    try:
        service = PolicyService(policy, recorder=recorder)
    except Exception:
        if recorder is not None:
            recorder.close()
        raise
    try:
        PolicyServer(service, bind=args.bind).run()
    finally:
        service.close()


if __name__ == "__main__":
    main()
