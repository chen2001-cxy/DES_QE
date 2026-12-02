"""重建器与选择基线的单元测试。

重点是第 3 个测试：**未观测位置的真值改动不能影响重建结果**，
这是"在线可用、不偷看真值"这条硬约束的机器可检验版本。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qe.recon import LaplacianReconstructor, ReconConfig, build_climatology, climatology_series
from qe.select import (
    budget_size,
    select_greedy_online,
    select_random,
    select_topk,
    train_variability,
)

ROOT = Path(__file__).resolve().parents[1]

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()


def tiny_graph(n: int = 6, shortcut: bool = True) -> np.ndarray:
    """环状图，可选一条捷径，返回对称归一化拉普拉斯。

    规则图（无捷径）时它对常数向量有零空间，可用于检验"常数先验是驻点"。
    """
    adj = np.zeros((n, n))
    for i in range(n):
        adj[i, (i + 1) % n] = 1.0
        adj[(i + 1) % n, i] = 1.0
    if shortcut:
        adj[0, 3] = adj[3, 0] = 1.0
    degree = adj.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(degree)
    return np.eye(n) - adj * inv_sqrt[:, None] * inv_sqrt[None, :]


def tiny_case(seed: int = 0):
    rng = np.random.default_rng(seed)
    n, t = 6, 8
    values = rng.normal(size=(t, n))
    valid = np.ones((t, n), dtype=bool)
    observed = np.zeros((t, n), dtype=bool)
    for step in range(t):
        observed[step, rng.choice(n, size=2, replace=False)] = True
    return values, valid, observed


# ------------------------------------------------------------------ 重建器
def test_constant_prior_is_fixed_point() -> None:
    """完全没有观测时，常数先验应当原样保留（拉普拉斯零空间）。"""
    values, valid, observed = tiny_case()
    observed = np.zeros_like(observed)
    clim = np.full(values.shape, 0.7)
    config = ReconConfig(alpha=0.5, beta=0.8, prior="climatology")
    est = LaplacianReconstructor(tiny_graph(shortcut=False), config).trajectory(
        values, valid, observed, climatology=clim
    ).estimates
    assert np.allclose(est, 0.7, atol=1e-12)


def test_observed_nodes_track_their_measurements() -> None:
    values, valid, observed = tiny_case()
    clim = np.zeros_like(values)
    config = ReconConfig(alpha=0.1, beta=0.9, prior="climatology")
    est = LaplacianReconstructor(tiny_graph(shortcut=False), config).trajectory(
        values, valid, observed, climatology=clim
    ).estimates
    # 观测位置被强锚定，未观测位置不被锚定
    obs_err = np.abs(est - values)[observed].mean()
    miss_err = np.abs(est - values)[~observed].mean()
    assert obs_err < 0.15 * miss_err


def test_unobserved_truth_never_used() -> None:
    """把未观测位置的真值改成离谱值，重建结果必须逐元素不变。"""
    values, valid, observed = tiny_case()
    clim = np.zeros_like(values)
    config = ReconConfig(alpha=0.2, beta=0.7, prior="climatology")
    recon = LaplacianReconstructor(tiny_graph(), config)

    base = recon.trajectory(values, valid, observed, climatology=clim).estimates

    tampered = values.copy()
    tampered[~observed] = 1e6
    after = recon.trajectory(tampered, valid, observed, climatology=clim).estimates

    assert np.allclose(base, after)


def test_missing_climatology_is_rejected() -> None:
    values, valid, observed = tiny_case()
    config = ReconConfig(alpha=0.2, beta=0.7, prior="climatology")
    with pytest.raises(ValueError):
        LaplacianReconstructor(tiny_graph(), config).trajectory(values, valid, observed)


def test_climatology_series_matches_table() -> None:
    import pandas as pd

    n = 4
    rng = np.random.default_rng(0)
    table = rng.normal(size=(n, 2, 24))
    stamps = pd.date_range("2012-03-05 00:00", periods=48, freq="5min")  # 周一
    series = climatology_series(table, pd.DatetimeIndex(stamps))
    assert series.shape == (48, n)
    assert np.allclose(series[0], table[:, 0, 0])
    assert np.allclose(series[12], table[:, 0, 1])


# ------------------------------------------------------------------ 选择
def test_budget_size_rounding() -> None:
    assert budget_size(0.1, 207) == 21
    assert budget_size(0.5, 207) == 104
    assert budget_size(0.001, 10) == 1


def test_each_method_uses_exactly_k_nodes() -> None:
    n, steps, k = 8, 12, 4
    values = np.random.default_rng(0).normal(size=(steps, n))
    valid = np.ones_like(values, dtype=bool)

    masks = select_random(steps, n, k, seed=0).masks
    assert masks.shape == (steps, n)
    assert np.all(masks.sum(axis=1) == k)

    scores = np.arange(n, dtype=float)
    topk = select_topk(scores, k, steps).masks
    assert np.all(topk.sum(axis=1) == k)
    assert topk[0].sum() == k and np.array_equal(topk[0], topk[-1])

    greedy = select_greedy_online(tiny_graph(n), 0.3, 0.6, k, values, valid, scores, mode="staleness")
    assert np.all(greedy.masks.sum(axis=1) == k)


def test_random_is_reproducible_by_seed() -> None:
    a = select_random(5, 6, 2, seed=7).masks
    b = select_random(5, 6, 2, seed=7).masks
    c = select_random(5, 6, 2, seed=8).masks
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_greedy_switches_over_time_with_staleness() -> None:
    """陈旧度权重必须让选择随时间变化，否则它就不是动态基线。"""
    n, steps, k = 8, 30, 3
    rng = np.random.default_rng(0)
    values = rng.normal(size=(steps, n))
    valid = np.ones_like(values, dtype=bool)
    variability = np.ones(n)
    greedy = select_greedy_online(tiny_graph(n), 0.3, 0.6, k, values, valid, variability, mode="staleness")
    assert greedy.switch_rate() > 0.05


def test_train_variability_ignores_invalid_pairs() -> None:
    values = np.array([[0.0], [1.0], [np.nan], [3.0]])
    valid = np.array([[True], [True], [False], [True]])
    scores = train_variability(values, valid, np.arange(4))
    # 只有 (0,1) 与 (2,3) 两对；第二对因第 2 步无效被排除 → 只剩 |1-0|
    assert scores[0] == pytest.approx(1.0)


# --------------------------------------------------- 动态贪心的变异性固定

def test_greedy_fixed_variability_is_value_invariant() -> None:
    """变异性固定时，选择只由陈旧度驱动，与观测值本身无关。"""
    n, steps, k = 8, 40, 3
    rng = np.random.default_rng(0)
    valid = np.ones((steps, n), dtype=bool)
    variability = np.linspace(0.1, 1.0, n)

    a = rng.normal(size=(steps, n))
    b = a * 100.0 + 50.0

    ma = select_greedy_online(tiny_graph(n), 0.2, 0.6, k, a, valid, variability, mode="staleness")
    mb = select_greedy_online(tiny_graph(n), 0.2, 0.6, k, b, valid, variability, mode="staleness")
    assert np.array_equal(ma.masks, mb.masks)
    assert ma.switch_rate() > 0.0




def test_trajectory_selective_eval_matches_full() -> None:
    """只求解抽样时刻，结果应与全程求解在这些时刻一致。"""
    import numpy as np
    from qe.recon import LaplacianReconstructor, ReconConfig

    n, steps = 6, 30
    rng = np.random.default_rng(3)
    lap = np.eye(n) * 2.0 - np.eye(n, k=1) - np.eye(n, k=-1)
    cfg = ReconConfig(prior="blend", alpha=0.05, beta=0.6, blend_gamma=0.9)
    recon = LaplacianReconstructor(lap, cfg)
    values = rng.normal(size=(steps, n))
    valid = np.ones_like(values, dtype=bool)
    observed = np.zeros_like(valid)
    observed[:, 0] = True
    observed[::3, 1] = True
    clim = np.zeros_like(values)
    init = np.zeros(n)

    full = recon.trajectory(values, valid, observed, climatology=clim, initial_last=init)
    eval_steps = np.array([0, 5, 11, 19, 29])
    part = recon.trajectory(
        values, valid, observed, climatology=clim, initial_last=init, eval_steps=eval_steps
    )
    assert np.allclose(full.estimates[eval_steps], part.estimates[eval_steps])
    assert full.steps_without_observation == part.steps_without_observation


def test_cholesky_cache_matches_direct_solve() -> None:
    import numpy as np
    from qe.recon import LaplacianReconstructor, ReconConfig

    n = 5
    lap = np.eye(n) * 2.0 - np.eye(n, k=1) - np.eye(n, k=-1)
    cfg = ReconConfig(prior="blend", alpha=0.1, beta=0.5)
    recon = LaplacianReconstructor(lap, cfg)
    rng = np.random.default_rng(1)
    observed = np.zeros(n, dtype=bool); observed[[0, 2]] = True
    y = rng.normal(size=n); prior = rng.normal(size=n)
    got = recon._solve(observed, y, prior)
    m = observed.astype(float)
    matrix = 0.1 * lap + np.diag(0.5 + 0.5 * m)
    want = np.linalg.solve(matrix, (1 - m) * 0.5 * prior + m * y)
    assert np.allclose(got, want)
    # 第二次命中缓存，结果仍一致
    assert np.allclose(recon._solve(observed, y, prior), want)


def test_cholesky_handles_missing_and_empty_observations() -> None:
    import numpy as np
    from qe.recon import LaplacianReconstructor, ReconConfig

    n = 6
    lap = np.eye(n) * 2.0 - np.eye(n, k=1) - np.eye(n, k=-1)
    recon = LaplacianReconstructor(lap, ReconConfig(prior="blend", alpha=0.1, beta=0.5))
    rng = np.random.default_rng(2)
    y = rng.normal(size=n); prior = rng.normal(size=n)
    for observed in (np.zeros(n, dtype=bool), np.array([True, False, True, False, False, True])):
        got = recon._solve(observed, y, prior)
        m = observed.astype(float)
        want = np.linalg.solve(0.1 * lap + np.diag(0.5 + 0.5 * m), (1 - m) * 0.5 * prior + m * y)
        assert np.allclose(got, want, rtol=1e-12, atol=1e-12)


def test_cholesky_cache_evicts_beyond_capacity() -> None:
    import numpy as np
    from qe.recon import LaplacianReconstructor, ReconConfig

    n = 8
    lap = np.eye(n) * 2.0 - np.eye(n, k=1) - np.eye(n, k=-1)
    recon = LaplacianReconstructor(lap, ReconConfig(prior="blend", alpha=0.1, beta=0.5))
    rng = np.random.default_rng(3)
    masks = []
    for value in range(40):
        observed = np.array([(value >> bit) & 1 for bit in range(n)], dtype=bool)
        masks.append(observed)
        recon._solve(observed, rng.normal(size=n), rng.normal(size=n))
    keys = [np.packbits(m).tobytes() for m in masks]
    assert len(set(k for k in keys)) == 40
    assert len(recon._factor_cache) == 32
    # 最早且未再访问的 8 个已被淘汰，后 32 个仍在
    assert all(k not in recon._factor_cache for k in keys[:8])
    assert all(k in recon._factor_cache for k in keys[8:])
    # 重新访问被淘汰项 → 增加一次 miss
    misses_before = recon.cache_misses
    recon._solve(masks[0], rng.normal(size=n), rng.normal(size=n))
    assert recon.cache_misses == misses_before + 1
    # 命中会刷新最近使用顺序：访问仍在缓存的 keys[20]，它移到最新端，
    # 随后插入新掩码时被淘汰的是最旧的 keys[8]，而不是 keys[20]
    hits_before = recon.cache_hits
    recon._solve(masks[20], rng.normal(size=n), rng.normal(size=n))
    assert recon.cache_hits == hits_before + 1
    recon._solve(np.array([False] * n, dtype=bool), rng.normal(size=n), rng.normal(size=n))
    assert keys[20] in recon._factor_cache
    assert keys[8] not in recon._factor_cache

def test_selective_eval_with_invalid_steps_and_empty_set() -> None:
    import numpy as np
    from qe.recon import LaplacianReconstructor, ReconConfig

    n, steps = 6, 24
    rng = np.random.default_rng(4)
    lap = np.eye(n) * 2.0 - np.eye(n, k=1) - np.eye(n, k=-1)
    recon = LaplacianReconstructor(lap, ReconConfig(prior="blend", alpha=0.05, beta=0.6))
    values = rng.normal(size=(steps, n))
    valid = np.ones_like(values, dtype=bool)
    valid[5:8] = False
    observed = np.zeros_like(valid)
    observed[::2, 0] = True
    clim = np.zeros_like(values)

    full = recon.trajectory(values, valid, observed, climatology=clim)
    eval_steps = np.array([0, 5, 9, 17, 23])
    part = recon.trajectory(values, valid, observed, climatology=clim, eval_steps=eval_steps)
    assert np.allclose(full.estimates[eval_steps], part.estimates[eval_steps], rtol=1e-12, atol=1e-12)
    assert full.steps_without_observation == part.steps_without_observation
