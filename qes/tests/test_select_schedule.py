"""固定时段切换（强制掩码行）选择器的回归测试。

覆盖：
- 全 False 的 forced 与 `select_greedy_online` 逐位一致；
- 强制行被原样采用、行内节点数必须为 0 或 K；
- 强制步读到的有效观测会更新 age，从而影响恢复后的动态决策；
- 强制步无效观测不会重置 age。
"""

from __future__ import annotations

import numpy as np
import pytest

from qe.select import select_greedy_online, select_greedy_online_schedule


def tiny_graph(n: int = 4) -> np.ndarray:
    adj = np.zeros((n, n))
    for i in range(n):
        adj[i, (i + 1) % n] = 1.0
        adj[(i + 1) % n, i] = 1.0
    degree = adj.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(degree)
    return np.eye(n) - adj * inv_sqrt[:, None] * inv_sqrt[None, :]


def test_empty_forced_rows_equal_plain_greedy() -> None:
    n, steps, k = 6, 12, 3
    rng = np.random.default_rng(0)
    values = rng.normal(size=(steps, n))
    valid = np.ones_like(values, dtype=bool)
    variability = np.linspace(0.2, 1.0, n)
    forced = np.zeros((steps, n), dtype=bool)

    plain = select_greedy_online(tiny_graph(n), 0.3, 0.6, k, values, valid, variability)
    scheduled = select_greedy_online_schedule(
        tiny_graph(n), 0.3, 0.6, k, values, valid, variability, forced=forced
    )
    assert np.array_equal(plain.masks, scheduled.masks)
    assert scheduled.meta["forced_steps"] == 0
    assert scheduled.meta["equivalent_to"] == "greedy_online_with_forced_rows"


def test_forced_rows_are_applied_verbatim() -> None:
    n, steps, k = 6, 8, 2
    rng = np.random.default_rng(1)
    values = rng.normal(size=(steps, n))
    valid = np.ones_like(values, dtype=bool)
    variability = np.linspace(0.2, 1.0, n)
    forced = np.zeros((steps, n), dtype=bool)
    forced[[1, 3, 6], 0] = True
    forced[[1, 3, 6], 5] = True

    scheduled = select_greedy_online_schedule(
        tiny_graph(n), 0.2, 0.6, k, values, valid, variability, forced=forced
    )
    for t in (1, 3, 6):
        assert np.array_equal(scheduled.masks[t], forced[t])
    assert scheduled.meta["forced_steps"] == 3


def test_forced_row_size_must_be_k() -> None:
    n, steps, k = 5, 4, 2
    values = np.zeros((steps, n))
    valid = np.ones((steps, n), dtype=bool)
    variability = np.linspace(0.2, 1.0, n)
    forced = np.zeros((steps, n), dtype=bool)
    forced[2, 0] = True  # 只有 1 个节点，应为 0 或 K=2

    with pytest.raises(ValueError):
        select_greedy_online_schedule(
            tiny_graph(n), 0.2, 0.6, k, values, valid, variability, forced=forced
        )


def test_forced_valid_observation_updates_age() -> None:
    """强制选中并读到节点 3 后，下一步不应再选它，而应选剩余最高权重节点。"""
    n, steps, k = 4, 3, 1
    values = np.zeros((steps, n))
    valid = np.ones((steps, n), dtype=bool)
    variability = np.array([0.1, 0.2, 0.3, 0.9])
    forced = np.zeros((steps, n), dtype=bool)
    forced[0, 3] = True

    scheduled = select_greedy_online_schedule(
        tiny_graph(n), 0.0, 0.6, k, values, valid, variability, forced=forced
    )
    assert np.array_equal(np.flatnonzero(scheduled.masks[0]), [3])
    assert np.array_equal(np.flatnonzero(scheduled.masks[1]), [2])
    assert np.array_equal(np.flatnonzero(scheduled.masks[2]), [1])


def test_forced_invalid_observation_keeps_staleness() -> None:
    """强制选中但未读到（valid=False）时 age 不重置，下一步仍选它。"""
    n, steps, k = 4, 3, 1
    values = np.zeros((steps, n))
    valid = np.ones((steps, n), dtype=bool)
    valid[0, 3] = False
    variability = np.array([0.1, 0.2, 0.3, 0.9])
    forced = np.zeros((steps, n), dtype=bool)
    forced[0, 3] = True

    scheduled = select_greedy_online_schedule(
        tiny_graph(n), 0.0, 0.6, k, values, valid, variability, forced=forced
    )
    assert np.array_equal(np.flatnonzero(scheduled.masks[1]), [3])
