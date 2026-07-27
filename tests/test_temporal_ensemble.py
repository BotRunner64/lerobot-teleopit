from __future__ import annotations

import numpy as np
import pytest

from lerobot_teleopit.policy.temporal_ensemble import TemporalChunkEnsembler


def _chunk(size: int, *, joint: float = 0.0, quaternion_sign: float = 1.0) -> np.ndarray:
    actions = np.zeros((size, 50), dtype=np.float32)
    actions[:, 2] = 0.78
    actions[:, 3] = quaternion_sign
    actions[:, 7] = joint
    actions[:, 36:48] = 0.5
    return actions


def test_first_chunk_is_unchanged() -> None:
    ensembler = TemporalChunkEnsembler(chunk_size=15, coefficient=0.01)
    actions = _chunk(15, joint=0.25)

    actual = ensembler.update(actions, source_timestamp_ns=1_000_000_000)

    np.testing.assert_array_equal(actual, actions)
    assert ensembler.cached_chunks == 1


def test_three_frame_stride_blends_the_overlap_and_keeps_new_tail() -> None:
    ensembler = TemporalChunkEnsembler(chunk_size=15, coefficient=0.01)
    old = _chunk(15, joint=0.0)
    new = _chunk(15, joint=1.0)
    ensembler.update(old, source_timestamp_ns=1_000_000_000)

    actual = ensembler.update(new, source_timestamp_ns=1_100_000_000)

    new_weight = np.exp(-0.01) / (1.0 + np.exp(-0.01))
    np.testing.assert_allclose(actual[:12, 7], new_weight, rtol=0.0, atol=1e-7)
    np.testing.assert_array_equal(actual[12:, 7], np.ones(3, dtype=np.float32))


def test_irregular_request_time_interpolates_old_chunk_before_aggregation() -> None:
    ensembler = TemporalChunkEnsembler(chunk_size=15, coefficient=0.01)
    old = _chunk(15)
    old[:, 7] = np.arange(15, dtype=np.float32)
    new = _chunk(15, joint=10.0)
    ensembler.update(old, source_timestamp_ns=1_000_000_000)

    actual = ensembler.update(new, source_timestamp_ns=1_050_000_000)

    old_weight = 1.0 / (1.0 + np.exp(-0.01))
    new_weight = 1.0 - old_weight
    expected = 1.5 * old_weight + 10.0 * new_weight
    assert actual[0, 7] == pytest.approx(expected, abs=1e-7)


def test_equivalent_quaternion_signs_do_not_cancel() -> None:
    ensembler = TemporalChunkEnsembler(chunk_size=15, coefficient=0.01)
    ensembler.update(
        _chunk(15, quaternion_sign=1.0),
        source_timestamp_ns=1_000_000_000,
    )

    actual = ensembler.update(
        _chunk(15, quaternion_sign=-1.0),
        source_timestamp_ns=1_100_000_000,
    )

    np.testing.assert_allclose(np.abs(actual[:, 3]), 1.0, rtol=0.0, atol=1e-7)
    np.testing.assert_array_equal(actual[:, 4:7], np.zeros((15, 3), dtype=np.float32))
    np.testing.assert_allclose(
        np.linalg.norm(actual[:, 3:7], axis=1),
        1.0,
        rtol=0.0,
        atol=1e-7,
    )


def test_reset_discards_previous_session_predictions() -> None:
    ensembler = TemporalChunkEnsembler(chunk_size=15, coefficient=0.01)
    ensembler.update(_chunk(15, joint=0.0), source_timestamp_ns=1_000_000_000)
    ensembler.reset()
    new = _chunk(15, joint=1.0)

    actual = ensembler.update(new, source_timestamp_ns=2_000_000_000)

    np.testing.assert_array_equal(actual, new)
    assert ensembler.cached_chunks == 1


def test_source_timestamps_must_increase_within_a_session() -> None:
    ensembler = TemporalChunkEnsembler(chunk_size=15, coefficient=0.01)
    actions = _chunk(15)
    ensembler.update(actions, source_timestamp_ns=1_000_000_000)

    with pytest.raises(ValueError, match="timestamps must increase"):
        ensembler.update(actions, source_timestamp_ns=1_000_000_000)


@pytest.mark.parametrize("coefficient", [-0.01, float("nan"), float("inf")])
def test_coefficient_must_be_finite_and_non_negative(coefficient: float) -> None:
    with pytest.raises(ValueError, match="coefficient"):
        TemporalChunkEnsembler(chunk_size=15, coefficient=coefficient)
