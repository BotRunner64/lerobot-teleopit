from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from lerobot_teleopit.training.gradient_accumulation import (
    MicrobatchingPreprocessor,
    infer_batch_size,
    update_policy_with_gradient_accumulation,
)


class LinearPolicy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))
        self.batch_sizes: list[int] = []
        self.update_calls = 0

    def forward(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        self.batch_sizes.append(len(batch["x"]))
        loss = ((self.weight * batch["x"] - batch["y"]) ** 2).mean()
        return loss, {"component": loss.detach()}

    def update(self) -> None:
        self.update_calls += 1


class FakeAccelerator:
    def __init__(self) -> None:
        self.backward_calls = 0
        self.no_sync_calls = 0

    def autocast(self):
        return nullcontext()

    def no_sync(self, policy: torch.nn.Module):
        self.no_sync_calls += 1
        return nullcontext()

    def backward(self, loss: torch.Tensor) -> None:
        self.backward_calls += 1
        loss.backward()

    def clip_grad_norm_(self, parameters: Any, max_norm: float) -> torch.Tensor:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def unwrap_model(self, policy: torch.nn.Module, **kwargs: Any) -> torch.nn.Module:
        return policy


def test_microbatches_are_preprocessed_separately_and_step_once() -> None:
    processed_sizes: list[int] = []

    def preprocess(batch: dict[str, Any]) -> dict[str, Any]:
        processed_sizes.append(len(batch["x"]))
        return batch

    raw_batch = {
        "x": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "y": torch.tensor([2.0, 4.0, 6.0, 8.0]),
        "task": ["pick"] * 4,
    }
    plan = MicrobatchingPreprocessor(preprocess, micro_batch_size=2)(raw_batch)
    policy = LinearPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    accelerator = FakeAccelerator()
    metrics = SimpleNamespace()

    metrics, outputs = update_policy_with_gradient_accumulation(
        metrics,
        policy,
        plan,
        optimizer,
        grad_clip_norm=0,
        accelerator=accelerator,
        expected_accumulation_steps=2,
    )

    assert processed_sizes == [2, 2]
    assert policy.batch_sizes == [2, 2]
    assert accelerator.backward_calls == 2
    assert accelerator.no_sync_calls == 1
    assert policy.update_calls == 1
    assert policy.weight.item() == pytest.approx(3.0)
    assert metrics.loss == pytest.approx(30.0)
    assert metrics.grad_norm == pytest.approx(30.0)
    assert outputs == {"component": pytest.approx(30.0)}


def test_partial_effective_batch_uses_sample_weighted_microbatch_losses() -> None:
    raw_batch = {
        "x": torch.tensor([1.0, 2.0, 3.0]),
        "y": torch.tensor([2.0, 4.0, 6.0]),
    }
    plan = MicrobatchingPreprocessor(lambda batch: batch, micro_batch_size=2)(raw_batch)
    policy = LinearPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)

    metrics, _ = update_policy_with_gradient_accumulation(
        SimpleNamespace(),
        policy,
        plan,
        optimizer,
        grad_clip_norm=0,
        accelerator=FakeAccelerator(),
        expected_accumulation_steps=2,
    )

    assert policy.weight.item() == pytest.approx(28.0 / 15.0)
    assert metrics.loss == pytest.approx(56.0 / 3.0)


def test_batch_size_is_inferred_from_nested_tensor_not_language_sequence() -> None:
    batch = {
        "task": ["pick", "place"],
        "observation": {"state": torch.zeros(2, 68)},
    }

    assert infer_batch_size(batch) == 2
