"""合成效用函数上的分解正确性测试（方案 B 的前置条件）。"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qe.combine import day_block_bootstrap, decomposition_table, interaction_conclusion, marginal, mobius  # noqa: E402

NODES = [0, 1, 2, 3]
A = {i: 0.5 + 0.1 * i for i in NODES}
B = {(0, 1): 0.3, (1, 2): -0.2, (2, 3): 0.4}
C = {(0, 1, 2): 0.7, (1, 2, 3): -0.5}


def additive(subset):
    return sum(A[i] for i in subset)


def pairwise(subset):
    return additive(subset) + sum(b for (i, j), b in B.items() if i in subset and j in subset)


def with_triple(subset):
    return pairwise(subset) + sum(c for tri, c in C.items() if set(tri) <= set(subset))


def test_pure_additive_decomposition() -> None:
    table = decomposition_table(additive, NODES)
    for i in NODES:
        assert table["singles"][(i,)] == pytest.approx(A[i])
    for pair, value in table["pairs"].items():
        assert value == pytest.approx(0.0)
    for value in table["triples"].values():
        assert value == pytest.approx(0.0)


def test_pure_pairwise_decomposition() -> None:
    table = decomposition_table(pairwise, NODES)
    for pair in itertools.combinations(NODES, 2):
        assert table["pairs"][pair] == pytest.approx(B.get(pair, 0.0))
    for value in table["triples"].values():
        assert value == pytest.approx(0.0)


def test_third_order_is_recovered() -> None:
    table = decomposition_table(with_triple, NODES)
    for triple in itertools.combinations(NODES, 3):
        assert table["triples"][triple] == pytest.approx(C.get(triple, 0.0))
    for pair in itertools.combinations(NODES, 2):
        assert table["pairs"][pair] == pytest.approx(B.get(pair, 0.0))


def test_marginal_is_context_independent_for_additive() -> None:
    assert marginal(additive, (), 2) == pytest.approx(A[2])
    assert marginal(additive, (0, 1), 2) == pytest.approx(A[2])


def test_marginal_changes_with_pairwise_context() -> None:
    # 节点 2 加入 {1} 时含 (1,2) 交互；加入 {3} 时不含
    assert marginal(pairwise, (1,), 2) == pytest.approx(A[2] + B[(1, 2)])
    assert marginal(pairwise, (3,), 2) == pytest.approx(A[2] + B[(2, 3)])


def test_mobius_matches_explicit_formula() -> None:
    s = (0, 1, 2)
    explicit = (
        with_triple(s)
        - sum(with_triple((i, j)) for i, j in itertools.combinations(s, 2))
        + sum(with_triple((i,)) for i in s)
        - with_triple(())
    )
    assert mobius(with_triple, s) == pytest.approx(explicit)


def test_day_block_bootstrap_matches_bruteforce() -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    values = rng.normal(size=37)
    days = np.array([0] * 5 + [1] * 3 + [2] * 9 + [3] * 20)
    reps, seed = 5, 11
    fast = day_block_bootstrap(values, days, reps, seed)

    unique = np.unique(days)
    buckets = [values[days == d] for d in unique]
    rng2 = np.random.default_rng(seed)
    brute = []
    for _ in range(reps):
        pick = rng2.integers(0, len(unique), size=len(unique))
        brute.append(float(np.concatenate([buckets[i] for i in pick]).mean()))
    assert np.allclose(fast, brute)


def test_interaction_conclusion_uses_counts_not_ratios() -> None:
    # 1/3000 超阈 → 弱；比例为 0.00033，若用比例×总数反推可能舍入为 0
    label = interaction_conclusion([1], [3000], 0.001, [])
    assert "1/3000" in label
    assert interaction_conclusion([0], [3000], 0.001, []) .startswith("在最小阈值")
    assert "不存在" not in interaction_conclusion([0], [3000], 0.001, [])
    assert interaction_conclusion([10], [100], 0.001, ["a", "b"]) == "多个池中方向稳定，具备后续实验依据（仍需新数据确认）"
