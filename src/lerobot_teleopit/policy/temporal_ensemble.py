"""Timestamp-aligned temporal aggregation for overlapping ACT action chunks."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from lerobot_teleopit.policy.base import ACTION_DIM, DATASET_FPS

ROOT_QUATERNION = slice(3, 7)
QUATERNION_EPSILON = 1e-8
POSITION_EPSILON = 1e-6


@dataclass(frozen=True)
class _TimedChunk:
    source_timestamp_ns: int
    actions: np.ndarray


class TemporalChunkEnsembler:
    """Aggregate timestamp-aligned predictions from overlapping ACT chunks.

    LeRobot's native temporal ensembler assumes one prediction per environment
    step. This variant accepts irregular, lower-rate requests and aligns chunks
    with the source observation timestamps carried by the Teleopit protocol.
    """

    def __init__(
        self,
        *,
        chunk_size: int,
        action_fps: int = DATASET_FPS,
        coefficient: float = 0.01,
    ) -> None:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if not isinstance(action_fps, int) or isinstance(action_fps, bool) or action_fps <= 0:
            raise ValueError("action_fps must be a positive integer")
        if not np.isfinite(coefficient) or coefficient < 0.0:
            raise ValueError("temporal ensemble coefficient must be finite and >= 0")
        self.chunk_size = chunk_size
        self.action_fps = action_fps
        self.coefficient = float(coefficient)
        self._chunks: deque[_TimedChunk] = deque(maxlen=chunk_size)

    @property
    def cached_chunks(self) -> int:
        return len(self._chunks)

    def reset(self) -> None:
        self._chunks.clear()

    def update(self, actions: object, *, source_timestamp_ns: int) -> np.ndarray:
        chunk = self._validate_chunk(actions)
        timestamp_ns = self._validate_timestamp(source_timestamp_ns)
        if self._chunks and timestamp_ns <= self._chunks[-1].source_timestamp_ns:
            raise ValueError(
                "temporal ensemble source timestamps must increase: "
                f"last={self._chunks[-1].source_timestamp_ns}, received={timestamp_ns}"
            )

        self._discard_expired(timestamp_ns)
        self._chunks.append(_TimedChunk(timestamp_ns, chunk.copy()))

        ensembled = np.empty_like(chunk)
        for output_index in range(self.chunk_size):
            candidates = self._candidates(timestamp_ns, output_index)
            weights = self._weights(len(candidates))
            values = np.stack(candidates).astype(np.float64, copy=False)
            ensembled[output_index] = np.sum(values * weights[:, None], axis=0)
            ensembled[output_index, ROOT_QUATERNION] = self._average_quaternions(
                values[:, ROOT_QUATERNION], weights
            )
        return np.ascontiguousarray(ensembled, dtype=np.float32)

    def _discard_expired(self, current_timestamp_ns: int) -> None:
        last_index = self.chunk_size - 1
        while self._chunks:
            age_steps = (
                (current_timestamp_ns - self._chunks[0].source_timestamp_ns)
                * self.action_fps
                / 1e9
            )
            if age_steps <= last_index + POSITION_EPSILON:
                return
            self._chunks.popleft()

    def _candidates(self, current_timestamp_ns: int, output_index: int) -> list[np.ndarray]:
        candidates: list[np.ndarray] = []
        for timed_chunk in self._chunks:
            position = (
                (current_timestamp_ns - timed_chunk.source_timestamp_ns)
                * self.action_fps
                / 1e9
                + output_index
            )
            if -POSITION_EPSILON <= position <= self.chunk_size - 1 + POSITION_EPSILON:
                candidates.append(self._sample(timed_chunk.actions, position))
        if not candidates:
            raise AssertionError("The current ACT chunk must cover every output timestamp")
        return candidates

    def _sample(self, actions: np.ndarray, position: float) -> np.ndarray:
        clipped = float(np.clip(position, 0.0, self.chunk_size - 1))
        index0 = int(math.floor(clipped))
        index1 = min(index0 + 1, self.chunk_size - 1)
        if index0 == index1:
            return actions[index0].copy()
        alpha = clipped - index0
        sampled = (
            (1.0 - alpha) * actions[index0].astype(np.float64)
            + alpha * actions[index1].astype(np.float64)
        )
        sampled[ROOT_QUATERNION] = self._interpolate_quaternion(
            actions[index0, ROOT_QUATERNION],
            actions[index1, ROOT_QUATERNION],
            alpha,
        )
        return sampled

    def _weights(self, count: int) -> np.ndarray:
        log_weights = -self.coefficient * np.arange(count, dtype=np.float64)
        log_weights -= float(np.max(log_weights))
        weights = np.exp(log_weights)
        return weights / np.sum(weights)

    @classmethod
    def _interpolate_quaternion(
        cls,
        left: object,
        right: object,
        alpha: float,
    ) -> np.ndarray:
        lhs = cls._normalized_quaternion(left)
        rhs = cls._normalized_quaternion(right)
        if float(np.dot(lhs, rhs)) < 0.0:
            rhs = -rhs
        return cls._normalized_quaternion((1.0 - alpha) * lhs + alpha * rhs)

    @classmethod
    def _average_quaternions(cls, quaternions: np.ndarray, weights: np.ndarray) -> np.ndarray:
        aligned = np.asarray(quaternions, dtype=np.float64).copy()
        reference = cls._normalized_quaternion(aligned[0])
        aligned[0] = reference
        for index in range(1, len(aligned)):
            aligned[index] = cls._normalized_quaternion(aligned[index])
            if float(np.dot(reference, aligned[index])) < 0.0:
                aligned[index] *= -1.0
        return cls._normalized_quaternion(np.sum(aligned * weights[:, None], axis=0))

    @staticmethod
    def _normalized_quaternion(value: object) -> np.ndarray:
        quaternion = np.asarray(value, dtype=np.float64).reshape(-1)
        if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
            raise ValueError("temporal ensemble quaternion must be finite float[4]")
        norm = float(np.linalg.norm(quaternion))
        if norm < QUATERNION_EPSILON:
            raise ValueError("temporal ensemble quaternion has a near-zero norm")
        return quaternion / norm

    def _validate_chunk(self, values: object) -> np.ndarray:
        actions = np.asarray(values)
        expected = (self.chunk_size, ACTION_DIM)
        if actions.shape != expected or not np.issubdtype(actions.dtype, np.number):
            raise ValueError(f"temporal ensemble actions must have shape {expected}")
        if not np.all(np.isfinite(actions)):
            raise ValueError("temporal ensemble actions must be finite")
        return np.ascontiguousarray(actions, dtype=np.float32)

    @staticmethod
    def _validate_timestamp(value: object) -> int:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 <= value <= 2**63 - 1
        ):
            raise ValueError("temporal ensemble source_timestamp_ns must be a non-negative int64")
        return value
