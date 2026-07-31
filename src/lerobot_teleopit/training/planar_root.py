"""Install planar-relative XY and absolute-height labels into LeRobot training."""

from __future__ import annotations

import logging
from copy import deepcopy
from functools import wraps
from typing import Any

import numpy as np
from lerobot.datasets.compute_stats import RunningQuantileStats

from lerobot_teleopit.data.action_codec import (
    CANONICAL_ACTION_DIM,
    MODEL_ACTION_DIM,
    reference_action_pairs_to_model_actions,
)
from lerobot_teleopit.policy.planar_root_processor import (
    PROCESSOR_STEP_NAME,
    PlanarRelativeRootProcessorStep,
)

LOGGER = logging.getLogger(__name__)
_PATCH_MARKER = "_teleopit_planar_root_installed"


def compute_planar_root_action_stats(dataset: Any) -> dict[str, np.ndarray]:
    """Compute label statistics over every unpadded source/future pair."""

    reader = dataset._ensure_reader()
    if reader.hf_dataset is None:
        reader.load_and_activate()
    delta_indices = getattr(reader, "delta_indices", None)
    if not isinstance(delta_indices, dict) or "action" not in delta_indices:
        raise ValueError("Teleopit training dataset must provide an action chunk")
    offsets = list(delta_indices["action"])
    if offsets != list(range(len(offsets))) or not offsets:
        raise ValueError(
            "Teleopit planar-root training requires action offsets [0, 1, ..., T-1], "
            f"got {offsets}"
        )

    table = reader.hf_dataset.data
    actions = _fixed_size_list_column(table.column("action"), CANONICAL_ACTION_DIM)
    episode_indices = table.column("episode_index").combine_chunks().to_numpy(
        zero_copy_only=False
    )
    if len(actions) != len(episode_indices):
        raise AssertionError("Teleopit action/episode column length mismatch")

    tracker = RunningQuantileStats(quantile_list=[0.01, 0.99])

    for episode_index in np.unique(episode_indices):
        episode_actions = actions[episode_indices == episode_index]
        for offset in offsets:
            pair_count = len(episode_actions) - offset
            if pair_count <= 0:
                continue
            targets = episode_actions[offset:]
            anchors = episode_actions[:pair_count, :7]
            model_actions = reference_action_pairs_to_model_actions(anchors, targets)
            if offset == 0:
                model_actions[:, :2] = 0.0
                model_actions[:, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            tracker.update(model_actions)

    try:
        statistics = tracker.get_statistics()
    except ValueError as exc:
        raise ValueError(
            "Cannot compute Teleopit action statistics from fewer than two labels"
        ) from exc
    return {
        key: (
            np.asarray(value, dtype=np.int64)
            if key == "count"
            else np.asarray(value, dtype=np.float32)
        )
        for key, value in statistics.items()
    }


def _fixed_size_list_column(column: Any, width: int) -> np.ndarray:
    values = column.combine_chunks()
    flat = values.values.to_numpy(zero_copy_only=False)
    array = np.asarray(flat, dtype=np.float32)
    if array.size % width:
        raise ValueError(f"Teleopit action column size {array.size} is not divisible by {width}")
    return np.ascontiguousarray(array.reshape(-1, width))


def _install_action_stats(dataset: Any) -> None:
    stats = compute_planar_root_action_stats(dataset)
    dataset.meta.stats = deepcopy(dataset.meta.stats or {})
    dataset.meta.stats["action"] = stats
    action_feature = deepcopy(dataset.meta.features.get("action"))
    if not isinstance(action_feature, dict) or tuple(action_feature.get("shape", ())) != (
        CANONICAL_ACTION_DIM,
    ):
        raise ValueError("Teleopit training dataset action feature must be canonical float32[50]")
    names = action_feature.get("names")
    if not isinstance(names, list) or len(names) != CANONICAL_ACTION_DIM:
        raise ValueError("Teleopit training dataset action feature must define 50 names")
    action_feature["shape"] = [MODEL_ACTION_DIM]
    action_feature["names"] = [
        "root_delta.source_x",
        "root_delta.source_y",
        "root_pos.absolute_z",
        "root_delta.rotation6d_col0_x",
        "root_delta.rotation6d_col0_y",
        "root_delta.rotation6d_col0_z",
        "root_delta.rotation6d_col1_x",
        "root_delta.rotation6d_col1_y",
        "root_delta.rotation6d_col1_z",
        *names[7:],
    ]
    dataset.meta.info.features = {
        **deepcopy(dataset.meta.features),
        "action": action_feature,
    }
    LOGGER.info(
        "Computed planar-relative XY, absolute-Z rot6d statistics: labels=%d horizon=%d",
        int(stats["count"][0]),
        len(dataset.reader.delta_indices["action"]),
    )


def _insert_processor_step(preprocessor: Any) -> None:
    names = [getattr(step.__class__, "_registry_name", None) for step in preprocessor.steps]
    if PROCESSOR_STEP_NAME in names:
        return
    insertion_targets = ("normalizer_processor", "groot_n1_7_pack_inputs_v1")
    try:
        index = next(names.index(name) for name in insertion_targets if name in names)
    except StopIteration as exc:
        raise ValueError(
            "Teleopit could not locate the policy action-normalization/packing processor"
        ) from exc
    preprocessor.steps = [
        *preprocessor.steps[:index],
        PlanarRelativeRootProcessorStep(),
        *preprocessor.steps[index:],
    ]


def install_planar_root_training(lerobot_train: Any) -> None:
    """Patch only the two stock construction seams needed by Teleopit training."""

    if getattr(lerobot_train, _PATCH_MARKER, False):
        return

    original_make_datasets = lerobot_train.make_train_eval_datasets
    original_make_processors = lerobot_train.make_pre_post_processors

    @wraps(original_make_datasets)
    def make_train_eval_datasets(cfg: Any) -> tuple[Any, Any]:
        dataset, eval_dataset = original_make_datasets(cfg)
        _install_action_stats(dataset)
        if eval_dataset is not None:
            eval_dataset.meta.stats = deepcopy(dataset.meta.stats)
        return dataset, eval_dataset

    @wraps(original_make_processors)
    def make_pre_post_processors(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        preprocessor, postprocessor = original_make_processors(*args, **kwargs)
        _insert_processor_step(preprocessor)
        return preprocessor, postprocessor

    lerobot_train.make_train_eval_datasets = make_train_eval_datasets
    lerobot_train.make_pre_post_processors = make_pre_post_processors
    setattr(lerobot_train, _PATCH_MARKER, True)
