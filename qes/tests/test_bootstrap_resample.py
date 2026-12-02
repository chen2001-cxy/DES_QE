"""日块重采样：手算、频数矩阵等价性，以及旧写法确实错误的回归测试。"""

from __future__ import annotations

import numpy as np
import pytest

from qe.stats import indices_to_counts, resample_day_blocks


def test_hand_computed_unit_denominator() -> None:
    num = np.array([10.0, 20.0, 100.0])
    den = np.ones(3)
    indices = np.array([[0, 0, 2]])
    assert resample_day_blocks(num, den, indices)[0] == pytest.approx(40.0)


def test_hand_computed_weighted() -> None:
    num = np.array([10.0, 20.0])
    den = np.array([2.0, 3.0])
    indices = np.array([[0, 0, 1]])
    assert resample_day_blocks(num, den, indices)[0] == pytest.approx(40.0 / 7.0)


def test_old_matrix_multiplication_was_wrong() -> None:
    """旧写法 `indices @ num` 会把日期编号当成抽中次数。"""
    num = np.array([10.0, 20.0, 100.0])
    indices = np.array([[0, 0, 2]])
    wrong = (indices @ num) / (indices @ np.ones(3))
    correct = resample_day_blocks(num, np.ones(3), indices)
    assert wrong[0] == pytest.approx(200.0 / 2.0)
    assert correct[0] == pytest.approx(40.0)


def test_index_sampling_matches_frequency_matrix() -> None:
    rng = np.random.default_rng(20261116)
    n_days = 37
    num = rng.uniform(1.0, 100.0, n_days)
    den = rng.uniform(1.0, 10.0, n_days)
    indices = rng.integers(0, n_days, size=(1000, n_days))
    by_index = resample_day_blocks(num, den, indices)
    counts = indices_to_counts(indices, n_days)
    by_counts = (counts @ num) / (counts @ den)
    assert np.allclose(by_index, by_counts)
