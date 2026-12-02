"""Regression tests for set-utility Möbius interaction indexing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.diagnostics import (  # noqa: E402
    mean_abs_i2,
    second_order_interactions,
    subset_index_map,
    third_order_interactions,
)


def _subsets():
    return [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]


def test_index_map_uses_candidate_rows_not_node_ids():
    m = subset_index_map(_subsets())
    assert m[()] == 0
    assert m[(0,)] == 1
    assert m[(1, 2)] == 6
    assert m[(0, 1, 2)] == 7


def test_additive_utility_has_zero_i3_even_with_nonzero_empty():
    subsets = _subsets()
    values = np.zeros((2, len(subsets)))
    for i, s in enumerate(subsets):
        values[:, i] = 100.0 + sum(s)
    i3 = third_order_interactions(values, subsets)
    assert np.allclose(i3, 0.0)
    i2 = mean_abs_i2(values, subsets)
    assert np.allclose(i2, 0.0)


def test_known_pair_interaction_is_recovered():
    subsets = _subsets()
    values = np.zeros((1, len(subsets)))
    for i, s in enumerate(subsets):
        values[0, i] = sum(s)
    values[0, subset_index_map(subsets)[(0, 1)]] += 0.4
    i2 = mean_abs_i2(values, subsets)
    assert np.isclose(i2[0], 0.4 / 3)
    vals = np.abs(second_order_interactions(values, subsets)[0])
    assert np.isclose(vals.max(), 0.4)


def test_known_third_order_term_is_recovered():
    subsets = _subsets()
    values = np.zeros((1, len(subsets)))
    for i, s in enumerate(subsets):
        values[0, i] = sum(s)
    values[0, subset_index_map(subsets)[(0, 1, 2)]] += 0.7
    i3 = third_order_interactions(values, subsets)
    assert i3.shape == (1, 1)
    assert np.isclose(i3[0, 0], 0.7)
