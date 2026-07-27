from __future__ import annotations

import pytest

from lerobot_teleopit.policy.groot_rtc import GrootRTCController


def _actions(torch, horizon: int = 10):
    actions = torch.zeros((1, horizon, 2), dtype=torch.float32)
    actions[0, :, 0] = torch.arange(horizon, dtype=torch.float32)
    actions[0, :, 1] = 10.0 + torch.arange(horizon, dtype=torch.float32)
    return actions


def test_groot_rtc_aligns_fractional_timestamp_and_estimates_delay() -> None:
    torch = pytest.importorskip("torch")
    controller = GrootRTCController(
        torch,
        action_horizon=10,
        execution_horizon=4,
        action_fps=30,
    )

    first = controller.prepare(1_000_000_000)
    assert first.prev_chunk_left_over is None
    assert first.inference_delay == 0

    controller.commit(
        _actions(torch),
        source_timestamp_ns=1_000_000_000,
        latency_s=0.09,
    )
    prepared = controller.prepare(1_050_000_000)

    assert prepared.inference_delay == 3
    assert prepared.source_age_steps == pytest.approx(1.5)
    assert prepared.overlap_steps == 4
    assert prepared.estimated_latency_ms == pytest.approx(90.0)
    torch.testing.assert_close(
        prepared.prev_chunk_left_over,
        torch.tensor([[[1.5, 11.5], [2.5, 12.5], [3.5, 13.5], [4.5, 14.5]]]),
    )


def test_groot_rtc_truncates_tail_and_drops_expired_prefix() -> None:
    torch = pytest.importorskip("torch")
    controller = GrootRTCController(
        torch,
        action_horizon=10,
        execution_horizon=4,
        action_fps=30,
    )
    controller.commit(
        _actions(torch),
        source_timestamp_ns=1_000_000_000,
        latency_s=0.01,
    )

    tail = controller.prepare(1_000_000_000 + int(round(8.5 / 30.0 * 1e9)))
    assert tail.overlap_steps == 1
    torch.testing.assert_close(
        tail.prev_chunk_left_over,
        torch.tensor([[[8.5, 18.5]]]),
    )

    expired = controller.prepare(1_400_000_000)
    assert expired.prev_chunk_left_over is None
    assert expired.overlap_steps == 0


def test_groot_rtc_reset_clears_chunk_and_latency() -> None:
    torch = pytest.importorskip("torch")
    controller = GrootRTCController(
        torch,
        action_horizon=10,
        execution_horizon=4,
        action_fps=30,
    )
    controller.commit(
        _actions(torch),
        source_timestamp_ns=1_000_000_000,
        latency_s=0.09,
    )

    controller.reset()
    prepared = controller.prepare(2_000_000_000)

    assert prepared.prev_chunk_left_over is None
    assert prepared.inference_delay == 0
    assert prepared.estimated_latency_ms == 0.0


def test_groot_rtc_rejects_invalid_horizon_and_non_monotonic_time() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="must not exceed"):
        GrootRTCController(
            torch,
            action_horizon=4,
            execution_horizon=5,
            action_fps=30,
        )

    controller = GrootRTCController(
        torch,
        action_horizon=10,
        execution_horizon=4,
        action_fps=30,
    )
    controller.commit(
        _actions(torch),
        source_timestamp_ns=1_000_000_000,
        latency_s=0.01,
    )
    with pytest.raises(ValueError, match="timestamps must increase"):
        controller.prepare(1_000_000_000)
