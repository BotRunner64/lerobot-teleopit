"""Timestamp-aligned state for native GR00T N1.7 Real-Time Chunking."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

POSITION_EPSILON = 1e-6


@dataclass(frozen=True)
class GrootRTCInputs:
    """RTC guidance prepared for one source observation."""

    prev_chunk_left_over: Any | None
    inference_delay: int
    source_age_steps: float | None
    overlap_steps: int
    estimated_latency_ms: float


class GrootRTCController:
    """Cache model-space chunks and align their leftovers to onboard time.

    GR00T's native RTC path consumes the unprocessed output from the preceding
    ``predict_action_chunk`` call. Teleopit executes the postprocessed form of
    that same chunk against its source observation timestamp, so the host can
    recover the corresponding model-space prefix without changing the network
    protocol.
    """

    def __init__(
        self,
        torch: Any,
        *,
        action_horizon: int,
        execution_horizon: int,
        action_fps: int,
        latency_window: int = 100,
    ) -> None:
        self._validate_positive_integer("action_horizon", action_horizon)
        self._validate_positive_integer("execution_horizon", execution_horizon)
        self._validate_positive_integer("action_fps", action_fps)
        self._validate_positive_integer("latency_window", latency_window)
        if execution_horizon > action_horizon:
            raise ValueError(
                "GR00T RTC execution_horizon must not exceed the effective action horizon "
                f"({execution_horizon} > {action_horizon})"
            )
        self._torch = torch
        self.action_horizon = action_horizon
        self.execution_horizon = execution_horizon
        self.action_fps = action_fps
        self._latencies_s: deque[float] = deque(maxlen=latency_window)
        self._source_timestamp_ns: int | None = None
        self._actions: Any | None = None

    def reset(self) -> None:
        self._latencies_s.clear()
        self._source_timestamp_ns = None
        self._actions = None

    def prepare(self, source_timestamp_ns: int) -> GrootRTCInputs:
        """Build the previous-chunk prefix for a new source observation."""

        timestamp_ns = self._validate_timestamp(source_timestamp_ns)
        estimated_latency_s = max(self._latencies_s, default=0.0)
        inference_delay = int(math.ceil(estimated_latency_s * self.action_fps))
        if self._actions is None or self._source_timestamp_ns is None:
            return GrootRTCInputs(
                prev_chunk_left_over=None,
                inference_delay=inference_delay,
                source_age_steps=None,
                overlap_steps=0,
                estimated_latency_ms=estimated_latency_s * 1000.0,
            )
        if timestamp_ns <= self._source_timestamp_ns:
            raise ValueError(
                "GR00T RTC source timestamps must increase: "
                f"last={self._source_timestamp_ns}, received={timestamp_ns}"
            )

        source_age_steps = (
            (timestamp_ns - self._source_timestamp_ns) * self.action_fps / 1e9
        )
        prefix = self._sample_prefix(source_age_steps)
        overlap_steps = 0 if prefix is None else int(prefix.shape[1])
        return GrootRTCInputs(
            prev_chunk_left_over=prefix,
            inference_delay=inference_delay,
            source_age_steps=source_age_steps,
            overlap_steps=overlap_steps,
            estimated_latency_ms=estimated_latency_s * 1000.0,
        )

    def commit(
        self,
        actions: object,
        *,
        source_timestamp_ns: int,
        latency_s: float,
    ) -> None:
        """Cache a successfully postprocessed and validated prediction."""

        timestamp_ns = self._validate_timestamp(source_timestamp_ns)
        if self._source_timestamp_ns is not None and timestamp_ns <= self._source_timestamp_ns:
            raise ValueError(
                "GR00T RTC source timestamps must increase: "
                f"last={self._source_timestamp_ns}, received={timestamp_ns}"
            )
        if not isinstance(actions, self._torch.Tensor):
            raise ValueError("GR00T RTC model-space actions must be a torch.Tensor")
        if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[1] != self.action_horizon:
            raise ValueError(
                "GR00T RTC model-space actions must have shape "
                f"[1, {self.action_horizon}, A], got {tuple(actions.shape)}"
            )
        if actions.shape[2] <= 0 or not bool(self._torch.isfinite(actions).all()):
            raise ValueError(
                "GR00T RTC model-space actions must be finite with a positive action dim"
            )
        latency = float(latency_s)
        if not math.isfinite(latency) or latency < 0.0:
            raise ValueError("GR00T RTC latency must be finite and >= 0")

        self._actions = actions.detach().clone()
        self._source_timestamp_ns = timestamp_ns
        self._latencies_s.append(latency)

    def _sample_prefix(self, source_age_steps: float) -> Any | None:
        actions = self._actions
        if actions is None:
            return None
        last_index = self.action_horizon - 1
        if source_age_steps > last_index + POSITION_EPSILON:
            return None

        count = min(
            self.execution_horizon,
            int(math.floor(last_index - source_age_steps + POSITION_EPSILON)) + 1,
        )
        if count <= 0:
            return None

        samples = []
        for offset in range(count):
            position = min(max(source_age_steps + offset, 0.0), float(last_index))
            index0 = int(math.floor(position))
            index1 = min(index0 + 1, last_index)
            alpha = position - index0
            if index0 == index1 or alpha <= POSITION_EPSILON:
                sample = actions[:, index0 : index0 + 1, :]
            else:
                sample = (
                    (1.0 - alpha) * actions[:, index0 : index0 + 1, :]
                    + alpha * actions[:, index1 : index1 + 1, :]
                )
            samples.append(sample)
        return self._torch.cat(samples, dim=1).contiguous()

    @staticmethod
    def _validate_positive_integer(name: str, value: object) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"GR00T RTC {name} must be a positive integer")

    @staticmethod
    def _validate_timestamp(value: object) -> int:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value <= 2**63 - 1
        ):
            raise ValueError("GR00T RTC source timestamp must be a non-negative int64")
        return value
