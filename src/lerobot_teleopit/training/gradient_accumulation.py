"""Gradient accumulation adapter for LeRobot's optimizer-update training loop.

LeRobot 0.6 counts one loop iteration as one optimizer update.  To preserve that
contract, the dataloader supplies one effective per-device batch and this module
splits it *before* policy preprocessing.  The processed micro-batches are then
forwarded one at a time and produce exactly one optimizer/scheduler update.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from numbers import Real
from types import ModuleType
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class MicrobatchPlan:
    """A raw dataloader batch that will be preprocessed one micro-batch at a time."""

    raw_batch: Any
    preprocessor: Callable[[Any], Any]
    micro_batch_size: int
    batch_size: int

    def __iter__(self):
        for start in range(0, self.batch_size, self.micro_batch_size):
            stop = min(start + self.micro_batch_size, self.batch_size)
            raw_microbatch = slice_batch(self.raw_batch, start, stop, self.batch_size)
            yield self.preprocessor(raw_microbatch), stop - start

    def __len__(self) -> int:
        return (self.batch_size + self.micro_batch_size - 1) // self.micro_batch_size


class MicrobatchingPreprocessor:
    """Delay preprocessing so GR00T visual tokens are built per micro-batch."""

    def __init__(self, preprocessor: Callable[[Any], Any], micro_batch_size: int) -> None:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        self._preprocessor = preprocessor
        self._micro_batch_size = micro_batch_size

    def __call__(self, batch: Any) -> MicrobatchPlan:
        batch_size = infer_batch_size(batch)
        return MicrobatchPlan(
            raw_batch=batch,
            preprocessor=self._preprocessor,
            micro_batch_size=self._micro_batch_size,
            batch_size=batch_size,
        )

    def __getattr__(self, name: str) -> Any:
        # Checkpoint serialization and Hub methods belong to the real pipeline.
        return getattr(self._preprocessor, name)


def infer_batch_size(batch: Any) -> int:
    """Read the leading sample dimension from a raw collated batch."""

    size = _find_batch_size(batch)
    if size is None or size <= 0:
        raise ValueError("Could not infer a positive batch dimension before preprocessing")
    return size


def _find_batch_size(value: Any) -> int | None:
    if isinstance(value, torch.Tensor):
        return int(value.shape[0]) if value.ndim > 0 else None
    if isinstance(value, np.ndarray):
        return int(value.shape[0]) if value.ndim > 0 else None
    if isinstance(value, Mapping):
        for child in value.values():
            size = _find_batch_size(child)
            if size is not None:
                return size
    return None


def slice_batch(value: Any, start: int, stop: int, batch_size: int) -> Any:
    """Slice sample-shaped leaves while leaving scalar/static metadata intact."""

    if isinstance(value, torch.Tensor):
        return value[start:stop] if value.ndim > 0 and value.shape[0] == batch_size else value
    if isinstance(value, np.ndarray):
        return value[start:stop] if value.ndim > 0 and value.shape[0] == batch_size else value
    if isinstance(value, Mapping):
        return {key: slice_batch(child, start, stop, batch_size) for key, child in value.items()}
    if isinstance(value, tuple) and len(value) == batch_size:
        return value[start:stop]
    if isinstance(value, list) and len(value) == batch_size:
        return value[start:stop]
    return value


def update_policy_with_gradient_accumulation(
    train_metrics: Any,
    policy: Any,
    batch: Any,
    optimizer: Any,
    grad_clip_norm: float,
    accelerator: Any,
    lr_scheduler: Any = None,
    lock: Any = None,
    sample_weighter: Any = None,
    *,
    expected_accumulation_steps: int,
) -> tuple[Any, dict[str, Any] | None]:
    """Run all micro-batches and perform exactly one optimizer update."""

    if not isinstance(batch, MicrobatchPlan):
        raise TypeError("Gradient accumulation requires the Teleopit micro-batching preprocessor")
    if len(batch) > expected_accumulation_steps:
        raise ValueError(
            f"Dataloader batch produced {len(batch)} micro-batches, exceeding configured "
            f"gradient accumulation steps ({expected_accumulation_steps})"
        )
    if sample_weighter is not None:
        raise ValueError("Sample weighting is not supported together with gradient accumulation")

    start_time = time.perf_counter()
    policy.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad()
    loss_value = 0.0
    weighted_outputs: list[tuple[dict[str, Any] | None, int]] = []
    try:
        for index, (microbatch, microbatch_size) in enumerate(batch):
            weight = microbatch_size / batch.batch_size
            sync_context = (
                accelerator.no_sync(policy) if index < len(batch) - 1 else nullcontext()
            )
            with sync_context:
                with accelerator.autocast():
                    loss, output_dict = policy.forward(microbatch)
                    scaled_loss = loss * weight
                accelerator.backward(scaled_loss)
            loss_value += float(loss.detach().item()) * weight
            weighted_outputs.append((output_dict, microbatch_size))

        if grad_clip_norm > 0:
            grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), float("inf"), error_if_nonfinite=False
            )

        with lock if lock is not None else nullcontext():
            optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
    except Exception:
        optimizer.zero_grad()
        raise

    optimizer.zero_grad()
    unwrapped_policy = accelerator.unwrap_model(policy, keep_fp32_wrapper=True)
    update = getattr(unwrapped_policy, "update", None)
    if callable(update):
        update()

    train_metrics.loss = loss_value
    train_metrics.grad_norm = _as_float(grad_norm)
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    if torch.cuda.is_available():
        train_metrics.gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
    return train_metrics, average_output_dicts(weighted_outputs)


def average_output_dicts(
    outputs: Sequence[tuple[dict[str, Any] | None, int]],
) -> dict[str, Any] | None:
    """Average scalar logging outputs over the effective local batch."""

    dictionaries = [(output, size) for output, size in outputs if output]
    if not dictionaries:
        return None

    result: dict[str, Any] = {}
    keys = set().union(*(output.keys() for output, _ in dictionaries if output is not None))
    for key in keys:
        values = [
            (output[key], size)
            for output, size in dictionaries
            if output is not None and key in output
        ]
        if all(_is_scalar(value) for value, _ in values):
            total_size = sum(size for _, size in values)
            result[key] = sum(_as_float(value) * size for value, size in values) / total_size
        else:
            result[key] = values[-1][0]
    return result


def _is_scalar(value: Any) -> bool:
    return isinstance(value, Real) or (
        isinstance(value, torch.Tensor) and value.numel() == 1
    )


def _as_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)


def install_gradient_accumulation(
    lerobot_train: ModuleType,
    *,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
) -> None:
    """Install the adapter into the imported LeRobot 0.6 training module."""

    if micro_batch_size <= 0 or gradient_accumulation_steps <= 1:
        raise ValueError(
            "Gradient accumulation installation requires positive values and steps > 1"
        )

    original_factory = lerobot_train.make_pre_post_processors

    def make_pre_post_processors(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        preprocessor, postprocessor = original_factory(*args, **kwargs)
        return MicrobatchingPreprocessor(preprocessor, micro_batch_size), postprocessor

    def update_policy(
        train_metrics: Any,
        policy: Any,
        batch: Any,
        optimizer: Any,
        grad_clip_norm: float,
        accelerator: Any,
        lr_scheduler: Any = None,
        lock: Any = None,
        sample_weighter: Any = None,
    ) -> tuple[Any, dict[str, Any] | None]:
        return update_policy_with_gradient_accumulation(
            train_metrics,
            policy,
            batch,
            optimizer,
            grad_clip_norm,
            accelerator,
            lr_scheduler,
            lock,
            sample_weighter,
            expected_accumulation_steps=gradient_accumulation_steps,
        )

    lerobot_train.make_pre_post_processors = make_pre_post_processors
    lerobot_train.update_policy = update_policy
