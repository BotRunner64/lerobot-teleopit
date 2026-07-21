"""Deterministic replay backend for exercising the deployment path."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lerobot_teleopit.data.action_codec import validate_canonical_actions
from lerobot_teleopit.policy.base import (
    MAX_ACTION_HORIZON,
    ActionChunk,
    Observation,
    PolicyDescription,
    PolicyError,
)


class ReplayPolicy:
    def __init__(
        self,
        actions: object,
        *,
        policy_id: str = "replay",
        start_frame: int = 0,
        chunk_size: int = 15,
        dataset_fps: int = 30,
    ) -> None:
        self._actions = validate_canonical_actions(actions)
        if len(self._actions) == 0:
            raise ValueError("ReplayPolicy requires at least one action frame")
        if not 0 <= start_frame < len(self._actions):
            raise ValueError(
                f"start_frame must be in [0, {len(self._actions) - 1}], got {start_frame}"
            )
        if not 1 <= chunk_size <= MAX_ACTION_HORIZON:
            raise ValueError(
                f"chunk_size must be in [1, {MAX_ACTION_HORIZON}], got {chunk_size}"
            )
        if dataset_fps <= 0:
            raise ValueError("dataset_fps must be positive")
        self._policy_id = policy_id
        self._start_frame = start_frame
        self._cursor = start_frame
        self._chunk_size = chunk_size
        self._dataset_fps = dataset_fps

    @classmethod
    def from_lerobot(
        cls,
        *,
        repo_id: str,
        root: str | Path,
        episode_index: int,
        start_frame: int = 0,
        chunk_size: int = 15,
    ) -> ReplayPolicy:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            raise RuntimeError(
                "ReplayPolicy.from_lerobot requires the dataset dependencies; "
                "install with `uv sync --extra dataset`"
            ) from exc
        dataset = LeRobotDataset(
            repo_id=repo_id,
            root=Path(root),
            episodes=[episode_index],
            return_uint8=True,
        )
        action_column = dataset.select_columns("action")
        actions = np.stack(
            [_to_numpy(action_column[index]["action"]) for index in range(len(dataset))]
        )
        return cls(
            actions,
            policy_id=f"replay:{repo_id}:episode-{episode_index:06d}",
            start_frame=start_frame,
            chunk_size=chunk_size,
            dataset_fps=int(dataset.fps),
        )

    def describe(self) -> PolicyDescription:
        return PolicyDescription(
            policy_type="replay",
            policy_id=self._policy_id,
            dataset_fps=self._dataset_fps,
            max_action_horizon=self._chunk_size,
        )

    def reset(self, session_id: str, task: str) -> None:
        del session_id, task
        self._cursor = self._start_frame

    def get_action(self, observation: Observation) -> ActionChunk:
        del observation
        if self._cursor >= len(self._actions):
            raise PolicyError("Replay episode is exhausted; reset the policy session")
        end = min(self._cursor + self._chunk_size, len(self._actions))
        chunk = self._actions[self._cursor : end].copy()
        self._cursor = end
        return ActionChunk(actions=chunk)


def _to_numpy(value: object) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)
