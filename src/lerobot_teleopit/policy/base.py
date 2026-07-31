"""Small policy boundary shared by replay and learned policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

OBSERVATION_SCHEMA = "teleopit-g1-joint-pos-dex-neck-state"
OBSERVATION_DIM = 43
ACTION_SCHEMA = "teleopit-g1-reference"
ACTION_DIM = 50
MODEL_ACTION_DIM = 52
ROOT_POSE_REPRESENTATION = "planar-relative-xy-absolute-z-relative-rot6d-v1"
DATASET_FPS = 30
MAX_ACTION_HORIZON = 50


@dataclass(frozen=True)
class PolicyDescription:
    policy_type: str
    policy_id: str
    dataset_fps: int = DATASET_FPS
    max_action_horizon: int = MAX_ACTION_HORIZON
    observation_schema: str = OBSERVATION_SCHEMA
    observation_dim: int = OBSERVATION_DIM
    action_schema: str = ACTION_SCHEMA
    action_dim: int = ACTION_DIM
    ready: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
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
    source_reference_root_pose: np.ndarray


@dataclass(frozen=True)
class ActionChunk:
    actions: np.ndarray


class Policy(Protocol):
    def describe(self) -> PolicyDescription: ...

    def reset(self, session_id: str, task: str) -> None: ...

    def get_action(self, observation: Observation) -> ActionChunk: ...


class PolicyError(RuntimeError):
    """An expected policy-level error safe to report to a protocol client."""
