"""F-1：自然日标签、PEMS 日期范围、池数量与 10% 预算的回归测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.data import load_dataset  # noqa: E402
from qe.select import budget_size, train_variability  # noqa: E402
from qe.splits import (  # noqa: E402
    complete_day_ranges,
    natural_day_labels,
    select_first_complete_dates,
)


def _stamps(days: int, steps: int = 288, short_day: int | None = None) -> pd.DatetimeIndex:
    rows = []
    start = pd.Timestamp("2017-05-01 00:00:00")
    t = start
    for d in range(days):
        n = short_day if (short_day and d == 0) else steps
        rows.append(pd.date_range(start + pd.Timedelta(days=d), periods=n, freq="5min"))
    return pd.DatetimeIndex(np.concatenate([r.values for r in rows]))


def test_natural_labels_do_not_shift_after_short_day() -> None:
    ts = _stamps(days=4, short_day=276)
    labels = natural_day_labels(ts)
    assert labels[0] == 0
    assert labels[275] == 0
    assert labels[276] == 1  # 断点后仍从下一自然日开始
    assert labels[-1] == 3


def test_complete_day_ranges_excludes_short_day() -> None:
    ts = _stamps(days=4, short_day=276)
    days = complete_day_ranges(ts)
    assert len(days) == 3
    assert all(stop - start == 288 for _, start, stop in days)


def test_select_first_complete_dates_stops_when_insufficient() -> None:
    ts = _stamps(days=3, short_day=276)
    with pytest.raises(ValueError):
        select_first_complete_dates(ts, 3)
    picked = select_first_complete_dates(ts, 2)
    assert len(picked) == 2


def test_pems_val_dates_are_first_twelve_days() -> None:
    ds = load_dataset("pems-bay", root=ROOT, processed_dir="data_processed/pems_bay_v2")
    val_ts = ds.timestamps[ds.split.val]
    picked = select_first_complete_dates(val_ts, 12)
    assert str(picked[0][0]) == "2017-05-07"
    assert str(picked[-1][0]) == "2017-05-18"
    assert all(stop - start == 288 for _, start, stop in picked)
    assert budget_size(0.1, ds.n_nodes) == 32


def test_pems_pools_nine_of_ten() -> None:
    spec = importlib.util.spec_from_file_location(
        "combo05", ROOT / "scripts/experiment1/05_combination_utility.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ds = load_dataset("pems-bay", root=ROOT, processed_dir="data_processed/pems_bay_v2")
    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))
    pools = module.build_pools(ds, variability, 10, set(), [2026, 2027, 2028])
    assert len(pools) == 9
    assert all(len(pool) == 10 for pool in pools.values())
    assert {"bfs_0", "random_2", "scattered_2"} <= set(pools)
