"""Small policy boundary shared by replay and learned policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class PolicyDescription:
    policy_type: str
    policy_id: str
    dataset_fps: int = 30
    max_action_horizon: int = 15
    observation_schema: str = "teleopit-g1-state-v1"
    observation_dim: int = 68
    action_schema: str = "teleopit-g1-reference-v1"
    action_dim: int = 50
    ready: bool = True

    def to_dict(self, *, protocol_version: int, protocol_sha256: str) -> dict[str, object]:
        return {
            "protocol_version": protocol_version,
            "protocol_sha256": protocol_sha256,
            "observation_schema": self.observation_schema,
            "observation_dim": self.observation_dim,
            "action_schema": self.action_schema,
            "action_dim": self.action_dim,
            "dataset_fps": self.dataset_fps,
            "max_action_horizon": self.max_action_horizon,
            "policy_type": self.policy_type,
            "policy_id": self.policy_id,
            "ready": self.ready,
        }


@dataclass(frozen=True)
class Observation:
    session_id: str
    sequence_id: int
    onboard_monotonic_timestamp_ns: int
    task: str
    jpeg_image: bytes
    state: np.ndarray


@dataclass(frozen=True)
class ActionChunk:
    actions: np.ndarray


class Policy(Protocol):
    def describe(self) -> PolicyDescription: ...

    def reset(self, session_id: str, task: str) -> None: ...

    def get_action(self, observation: Observation) -> ActionChunk: ...


class PolicyError(RuntimeError):
    """An expected policy-level error safe to report to a protocol client."""
