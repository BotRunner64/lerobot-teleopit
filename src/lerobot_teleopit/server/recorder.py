"""Asynchronous, host-side policy request recording for rollout diagnosis."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from lerobot_teleopit.policy.base import ACTION_DIM, Observation, PolicyDescription

LOGGER = logging.getLogger(__name__)

RECORDING_FORMAT = "lerobot-teleopit-policy-recording"
RECORDING_VERSION = 2
DEFAULT_QUEUE_SIZE = 128


@dataclass(frozen=True)
class _EventRecord:
    event: dict[str, object]


@dataclass(frozen=True)
class _RequestRecord:
    path: Path
    event: dict[str, object]
    jpeg_image: bytes
    state: np.ndarray
    source_reference_root_pose: np.ndarray
    actions: np.ndarray
    sequence_id: int
    source_timestamp_ns: int
    received_wall_time_ns: int
    received_monotonic_ns: int
    completed_monotonic_ns: int
    inference_ms: float


_RecordItem = _EventRecord | _RequestRecord | None


class PolicyRecorder:
    """Record policy inputs and final response chunks without blocking inference on disk I/O."""

    def __init__(
        self,
        root: str | Path,
        description: PolicyDescription,
        *,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        runtime_config: dict[str, object] | None = None,
    ) -> None:
        if not isinstance(queue_size, int) or isinstance(queue_size, bool) or queue_size <= 0:
            raise ValueError("policy recorder queue_size must be a positive integer")
        recording_root = Path(root).expanduser().resolve()
        recording_root.mkdir(parents=True, exist_ok=True)
        self.run_dir = self._create_run_directory(recording_root)
        (self.run_dir / "sessions").mkdir()
        self._description = description
        self._queue: queue.Queue[_RecordItem] = queue.Queue(maxsize=queue_size)
        self._closed = False
        self._dropped_records = 0
        self._drop_warning_emitted = False
        self._session_count = 0
        self._active_session_id: str | None = None
        self._active_session_dir: Path | None = None
        self._request_count = 0
        self._write_json(
            self.run_dir / "server.json",
            {
                "format": RECORDING_FORMAT,
                "version": RECORDING_VERSION,
                "created_wall_time_ns": time.time_ns(),
                "policy": description.to_dict(),
                "runtime_config": {} if runtime_config is None else runtime_config,
                "writer_queue_size": queue_size,
                "request_file_contents": {
                    "jpeg_image": "uint8[N], exact request JPEG bytes",
                    "state": "float32[43], canonical model state",
                    "source_reference_root_pose": (
                        "float32[7], session-local source reference xyz+wxyz"
                    ),
                    "actions": (
                        "float32[T,50], final synchronous server response after "
                        "policy adaptation"
                    ),
                },
            },
        )
        self._worker = threading.Thread(
            target=self._run_writer,
            name="teleopit-policy-recorder",
            daemon=True,
        )
        self._worker.start()
        self._enqueue(
            _EventRecord(
                {
                    "event": "server_start",
                    "wall_time_ns": time.time_ns(),
                    "monotonic_ns": time.monotonic_ns(),
                }
            )
        )
        LOGGER.info("Policy diagnostic recording enabled: %s", self.run_dir)

    def start_session(self, session_id: str, task: str) -> None:
        self._ensure_open()
        session_number = self._session_count
        self._session_count += 1
        slug = _safe_slug(session_id)
        session_dir = self.run_dir / "sessions" / f"{session_number:04d}_{slug}"
        request_dir = session_dir / "requests"
        request_dir.mkdir(parents=True)
        started_wall_time_ns = time.time_ns()
        started_monotonic_ns = time.monotonic_ns()
        self._write_json(
            session_dir / "session.json",
            {
                "format": RECORDING_FORMAT,
                "version": RECORDING_VERSION,
                "session_id": session_id,
                "task": task,
                "started_wall_time_ns": started_wall_time_ns,
                "started_monotonic_ns": started_monotonic_ns,
                "policy": self._description.to_dict(),
            },
        )
        self._active_session_id = session_id
        self._active_session_dir = session_dir
        self._request_count = 0
        self._enqueue(
            _EventRecord(
                {
                    "event": "reset",
                    "wall_time_ns": started_wall_time_ns,
                    "monotonic_ns": started_monotonic_ns,
                    "session_id": session_id,
                    "task": task,
                    "session_directory": session_dir.relative_to(self.run_dir).as_posix(),
                }
            )
        )

    def record_action(
        self,
        observation: Observation,
        actions: object,
        *,
        inference_ms: float,
        received_wall_time_ns: int,
        received_monotonic_ns: int,
        completed_monotonic_ns: int,
    ) -> None:
        self._ensure_open()
        session_dir = self._matching_session(observation.session_id)
        if session_dir is None:
            return
        action_array = np.ascontiguousarray(actions, dtype=np.float32)
        request_number = self._request_count
        self._request_count += 1
        filename = f"{request_number:06d}_seq-{observation.sequence_id:012d}.npz"
        path = session_dir / "requests" / filename
        relative_path = path.relative_to(self.run_dir).as_posix()
        event = {
            "event": "get_action",
            "ok": True,
            "wall_time_ns": int(received_wall_time_ns),
            "received_monotonic_ns": int(received_monotonic_ns),
            "completed_monotonic_ns": int(completed_monotonic_ns),
            "session_id": observation.session_id,
            "sequence_id": observation.sequence_id,
            "source_onboard_monotonic_timestamp_ns": (
                observation.onboard_monotonic_timestamp_ns
            ),
            "inference_ms": float(inference_ms),
            "horizon": len(action_array),
            "request_file": relative_path,
            **_action_metrics(action_array, observation.state),
        }
        self._enqueue(
            _RequestRecord(
                path=path,
                event=event,
                jpeg_image=bytes(observation.jpeg_image),
                state=np.ascontiguousarray(observation.state, dtype=np.float32).copy(),
                source_reference_root_pose=np.ascontiguousarray(
                    observation.source_reference_root_pose, dtype=np.float32
                ).copy(),
                actions=action_array.copy(),
                sequence_id=observation.sequence_id,
                source_timestamp_ns=observation.onboard_monotonic_timestamp_ns,
                received_wall_time_ns=int(received_wall_time_ns),
                received_monotonic_ns=int(received_monotonic_ns),
                completed_monotonic_ns=int(completed_monotonic_ns),
                inference_ms=float(inference_ms),
            )
        )

    def record_error(
        self,
        *,
        endpoint: str,
        code: str,
        message: str,
        observation: Observation | None = None,
        received_wall_time_ns: int | None = None,
        received_monotonic_ns: int | None = None,
    ) -> None:
        self._ensure_open()
        event: dict[str, object] = {
            "event": f"{endpoint}_error",
            "ok": False,
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "error_code": code,
            "error_message": message,
        }
        if self._active_session_id is not None:
            event["session_id"] = self._active_session_id
        if observation is None:
            self._enqueue(_EventRecord(event))
            return
        event.update(
            {
                "request_session_id": observation.session_id,
                "request_task": observation.task,
                "sequence_id": observation.sequence_id,
                "source_onboard_monotonic_timestamp_ns": (
                    observation.onboard_monotonic_timestamp_ns
                ),
            }
        )
        session_dir = self._matching_session(observation.session_id)
        if session_dir is None:
            self._enqueue(_EventRecord(event))
            return
        request_number = self._request_count
        self._request_count += 1
        filename = f"{request_number:06d}_seq-{observation.sequence_id:012d}_error.npz"
        path = session_dir / "requests" / filename
        event["request_file"] = path.relative_to(self.run_dir).as_posix()
        wall_time_ns = time.time_ns() if received_wall_time_ns is None else received_wall_time_ns
        monotonic_ns = (
            time.monotonic_ns() if received_monotonic_ns is None else received_monotonic_ns
        )
        self._enqueue(
            _RequestRecord(
                path=path,
                event=event,
                jpeg_image=bytes(observation.jpeg_image),
                state=np.ascontiguousarray(observation.state, dtype=np.float32).copy(),
                source_reference_root_pose=np.ascontiguousarray(
                    observation.source_reference_root_pose, dtype=np.float32
                ).copy(),
                actions=np.empty((0, ACTION_DIM), dtype=np.float32),
                sequence_id=observation.sequence_id,
                source_timestamp_ns=observation.onboard_monotonic_timestamp_ns,
                received_wall_time_ns=int(wall_time_ns),
                received_monotonic_ns=int(monotonic_ns),
                completed_monotonic_ns=time.monotonic_ns(),
                inference_ms=float("nan"),
            )
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(
            _EventRecord(
                {
                    "event": "server_stop",
                    "wall_time_ns": time.time_ns(),
                    "monotonic_ns": time.monotonic_ns(),
                    "dropped_records": self._dropped_records,
                }
            )
        )
        self._queue.put(None)
        self._worker.join()
        LOGGER.info(
            "Policy diagnostic recording closed: %s (dropped=%d)",
            self.run_dir,
            self._dropped_records,
        )

    def _matching_session(self, session_id: str) -> Path | None:
        if self._active_session_id == session_id and self._active_session_dir is not None:
            return self._active_session_dir
        LOGGER.warning(
            "Policy recorder ignored request for inactive session: active=%r received=%r",
            self._active_session_id,
            session_id,
        )
        return None

    def _enqueue(self, item: _RecordItem) -> None:
        if self._closed:
            return
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self._dropped_records += 1
            if not self._drop_warning_emitted:
                self._drop_warning_emitted = True
                LOGGER.warning(
                    "Policy recorder queue is full; dropping records (first drop at count=%d)",
                    self._dropped_records,
                )

    def _run_writer(self) -> None:
        events_path = self.run_dir / "events.jsonl"
        with events_path.open("a", encoding="utf-8") as stream:
            while True:
                item = self._queue.get()
                try:
                    if item is None:
                        return
                    if isinstance(item, _RequestRecord):
                        self._write_request(item)
                    stream.write(json.dumps(item.event, ensure_ascii=False, separators=(",", ":")))
                    stream.write("\n")
                    stream.flush()
                except Exception:
                    LOGGER.exception("Failed to write a policy diagnostic record")
                finally:
                    self._queue.task_done()

    def _write_request(self, item: _RequestRecord) -> None:
        temporary = item.path.with_suffix(".npz.tmp")
        try:
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    jpeg_image=np.frombuffer(item.jpeg_image, dtype=np.uint8),
                    state=item.state,
                    source_reference_root_pose=item.source_reference_root_pose,
                    actions=item.actions,
                    sequence_id=np.int64(item.sequence_id),
                    source_onboard_monotonic_timestamp_ns=np.int64(item.source_timestamp_ns),
                    received_wall_time_ns=np.int64(item.received_wall_time_ns),
                    received_monotonic_ns=np.int64(item.received_monotonic_ns),
                    completed_monotonic_ns=np.int64(item.completed_monotonic_ns),
                    inference_ms=np.float64(item.inference_ms),
                )
            os.replace(temporary, item.path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _create_run_directory(root: Path) -> Path:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        base_name = f"run-{timestamp}-pid-{os.getpid()}"
        for suffix in range(1000):
            candidate = root / (base_name if suffix == 0 else f"{base_name}-{suffix}")
            try:
                candidate.mkdir()
            except FileExistsError:
                continue
            return candidate
        raise FileExistsError(f"Cannot allocate a unique policy recording directory under {root}")

    @staticmethod
    def _write_json(path: Path, document: dict[str, object]) -> None:
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        try:
            temporary.write_text(
                json.dumps(document, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("policy recorder is closed")


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return (slug or "session")[:48]


def _action_metrics(actions: np.ndarray, state: object) -> dict[str, float]:
    state_array = np.asarray(state, dtype=np.float32).reshape(-1)
    joint_steps = np.diff(actions[:, 7:36], axis=0)
    arm_steps = np.diff(actions[:, 22:36], axis=0)
    joint_step_norms = np.linalg.norm(joint_steps, axis=1)
    arm_step_norms = np.linalg.norm(arm_steps, axis=1)
    last_early_index = min(2, len(actions) - 1)
    return {
        "joint_step_l2_mean": _mean_or_zero(joint_step_norms),
        "joint_step_l2_max": _max_or_zero(joint_step_norms),
        "arm_step_l2_mean": _mean_or_zero(arm_step_norms),
        "arm_step_l2_max": _max_or_zero(arm_step_norms),
        "arm_first_last_l2": float(np.linalg.norm(actions[-1, 22:36] - actions[0, 22:36])),
        "arm_first_three_l2": float(
            np.linalg.norm(actions[last_early_index, 22:36] - actions[0, 22:36])
        ),
        "root_xy_first_last_l2": float(np.linalg.norm(actions[-1, :2] - actions[0, :2])),
        "first_joint_target_state_mae_rad": float(
            np.mean(np.abs(actions[0, 7:36] - state_array[:29]))
        ),
        "first_arm_target_state_l2": float(
            np.linalg.norm(actions[0, 22:36] - state_array[15:29])
        ),
    }


def _mean_or_zero(values: np.ndarray) -> float:
    return 0.0 if len(values) == 0 else float(np.mean(values))


def _max_or_zero(values: np.ndarray) -> float:
    return 0.0 if len(values) == 0 else float(np.max(values))
