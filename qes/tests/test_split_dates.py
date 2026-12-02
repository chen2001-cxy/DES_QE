"""显式日期划分、PEMS-BAY 预算与逐步计时的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from qe.select import budget_size, select_greedy_online
from qe.splits import make_split_from_dates


def _timestamps(days: int, short_day: int | None = None) -> np.ndarray:
    """构造每天 288 步的时间轴；short_day 指定的那天少 12 步（模拟夏令时缺口）。"""
    base = np.datetime64("2017-01-01T00:00:00")
    chunks = []
    for d in range(days):
        n = 276 if short_day == d else 288
        start = base + np.timedelta64(d, "D")
        chunks.append(start + np.arange(n) * np.timedelta64(300, "s"))
    return np.concatenate(chunks)


def test_split_from_dates_keeps_short_day() -> None:
    ts = _timestamps(days=4, short_day=1)
    split = make_split_from_dates(ts, "2017-01-02", "2017-01-03")
    assert (split.train.start, split.train.stop) == (0, 288 + 276)
    assert (split.val.start, split.val.stop) == (564, 564 + 288)
    assert (split.test.start, split.test.stop) == (852, 852 + 288)
    # 三段起点都必须落在 00:00
    assert ts[split.val.start] == np.datetime64("2017-01-03T00:00:00")
    assert ts[split.test.start] == np.datetime64("2017-01-04T00:00:00")
    split.check()


def test_split_from_dates_rejects_bad_boundaries() -> None:
    ts = _timestamps(days=3)
    with pytest.raises(ValueError):
        make_split_from_dates(ts, "2016-12-31", "2017-01-01")  # 训练段为空
    with pytest.raises(ValueError):
        make_split_from_dates(ts, "2017-01-02", "2017-01-01")  # 顺序颠倒


@pytest.mark.parametrize(
    ("n_nodes", "expected"),
    [(207, [21, 41, 62, 104]), (325, [32, 65, 98, 162])],
)
def test_budget_size_unchanged(n_nodes: int, expected: list[int]) -> None:
    assert [budget_size(f, n_nodes) for f in (0.1, 0.2, 0.3, 0.5)] == expected


def _small_greedy(record: bool):
    n = 8
    laplacian = np.eye(n)
    values = np.zeros((5, n))
    valid = np.ones((5, n), dtype=bool)
    variability = np.ones(n)
    return select_greedy_online(
        laplacian, 0.05, 0.6, 2, values, valid, variability, gamma=0.9, record_timings=record
    )


def test_greedy_timings_optional_and_consistent() -> None:
    timed = _small_greedy(record=True)
    plain = _small_greedy(record=False)
    assert len(timed.meta["per_step_seconds"]) == 5
    assert all(t >= 0 for t in timed.meta["per_step_seconds"])
    assert "per_step_seconds" not in plain.meta
    assert np.array_equal(timed.masks, plain.masks)
