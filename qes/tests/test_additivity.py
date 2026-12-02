"""Möbius 交互项的基础性质：可加效用交互为零，已知交互可被还原。"""

from __future__ import annotations

import itertools

import pytest

from qe.combine import mobius


def test_additive_utility_has_zero_interactions() -> None:
    singles = {i: 1.5 + 0.2 * i for i in range(6)}

    def utility(subset: tuple[int, ...]) -> float:
        return sum(singles[i] for i in subset)

    for pair in itertools.combinations(range(6), 2):
        assert mobius(utility, pair) == pytest.approx(0.0, abs=1e-12)
    for triple in itertools.combinations(range(6), 3):
        assert mobius(utility, triple) == pytest.approx(0.0, abs=1e-12)


def test_pairwise_interaction_is_recovered_and_higher_order_is_zero() -> None:
    """一致的二阶模型：U(S) = Σ1 + 0.3·C(|S|,2)，三阶 Möbius 应为 0。"""

    def utility(subset: tuple[int, ...]) -> float:
        n = len(subset)
        return float(n) + 0.3 * n * (n - 1) / 2.0

    assert mobius(utility, (0, 1)) == pytest.approx(0.3, abs=1e-12)
    assert mobius(utility, (0, 1, 2)) == pytest.approx(0.0, abs=1e-12)
    assert mobius(utility, (0, 1, 2, 3)) == pytest.approx(0.0, abs=1e-12)
