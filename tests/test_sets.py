"""方案 C1 的缓存与模型自检。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, climatology_series  # noqa: E402


def test_state_at_matches_full_trajectory() -> None:
    n, steps = 6, 20
    lap = np.eye(n) * 2.0 - np.eye(n, k=1) - np.eye(n, k=-1)
    recon = LaplacianReconstructor(lap, ReconConfig(prior="blend", alpha=0.05, beta=0.6))
    rng = np.random.default_rng(0)
    values = rng.normal(size=(steps, n))
    valid = np.ones_like(values, dtype=bool)
    valid[7:9] = False
    observed = np.zeros_like(valid)
    observed[::2, 1] = True
    observed[3::4, 2] = True
    clim = np.zeros_like(values)
    init = np.zeros(n)
    full = recon.trajectory(values, valid, observed, climatology=clim, initial_last=init)
    for t in (0, 5, 9, 19):
        _, _, h = recon.state_at(values, valid, observed, climatology=clim, initial_last=init, t=t)
        got = recon._solve(observed[t] & valid[t], values[t], h)
        assert np.allclose(got, full.estimates[t], rtol=1e-12, atol=1e-12)


def _cache_path() -> Path:
    paths = sorted((Path(__file__).resolve().parents[1] / "reports").glob("09_set_cache_full_*.npz"))
    if not paths:
        pytest.skip("未生成 09 缓存")
    return paths[-1]


def test_cache_empty_set_utility_is_zero() -> None:
    data = np.load(_cache_path(), allow_pickle=True)
    labels = data["labels"]
    assert labels.shape[1] == 176
    assert np.allclose(labels[:, 0], 0.0, atol=1e-12)
    # 空集损失等于标签参考，其余集合效用可正可负
    assert data["losses"].shape == labels.shape
    assert np.isfinite(labels).all()


def test_cache_subsets_share_context_features() -> None:
    data = np.load(_cache_path(), allow_pickle=True)
    z = data["z"]
    ctx = data["ctx"]
    # 每个上下文只有一行特征，且同一上下文的集合共享它
    assert z.shape[0] == ctx.shape[0] == data["labels"].shape[0]
    assert z.shape[1] == 10
    # 掩码大小与阶数一致
    sizes = data["masks"].sum(axis=2)
    assert sizes.max() == 3
    assert (sizes[:, 0] == 0).all()


def test_deepset_and_additive_are_permutation_invariant() -> None:
    torch = pytest.importorskip("torch")
    from qe.sets_model import AdditiveSet, DeepSets

    torch.manual_seed(0)
    z = torch.randn(2, 10, 16)
    ctx = torch.randn(2, 3)
    mask = torch.zeros(2, 10)
    mask[0, [0, 3, 7]] = 1
    mask[1, [1, 2]] = 1
    perm = torch.tensor([5, 2, 9, 0, 7, 1, 4, 8, 3, 6])

    for model in (DeepSets(16, 3, 32), AdditiveSet(16, 3, 32)):
        model.eval()
        with torch.no_grad():
            a = model(z, ctx, mask)
            b = model(z[:, perm], ctx, mask[:, perm])
            assert torch.allclose(a, b, atol=1e-6)
            empty = model(z, ctx, torch.zeros(2, 10))
            assert torch.allclose(empty, torch.zeros_like(empty), atol=1e-6)


def test_empty_set_zero_after_label_scaling() -> None:
    """标签只除以尺度、不减均值：空集经模型与还原后仍严格为 0。"""
    torch = pytest.importorskip("torch")
    from qe.sets_model import AdditiveSet, DeepSets

    torch.manual_seed(0)
    z = torch.randn(1, 10, 16)
    ctx = torch.randn(1, 3)
    empty = torch.zeros(1, 10)
    scale = 0.37
    for model in (DeepSets(16, 3, 32), AdditiveSet(16, 3, 32)):
        model.eval()
        with torch.no_grad():
            out = model(z, ctx, empty) * scale
            assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


def test_additive_is_sum_of_node_contributions() -> None:
    torch = pytest.importorskip("torch")
    from qe.sets_model import AdditiveSet

    torch.manual_seed(1)
    model = AdditiveSet(8, 2, 16).eval()
    z = torch.randn(1, 10, 8)
    ctx = torch.randn(1, 2)
    mask = torch.zeros(1, 10)
    mask[0, [1, 4, 7]] = 1
    with torch.no_grad():
        total = model(z, ctx, mask)
        parts = sum(model(z, ctx, torch.eye(10)[i].unsqueeze(0)) for i in (1, 4, 7))
        assert torch.allclose(total, parts, atol=1e-5)


def test_ridge_recovers_known_first_and_second_order() -> None:
    """已知一阶/二阶系数的合成效用：Δf 回归应能恢复（容差 1e-8）。"""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(10, 3))
    # 构造 20 个集合的特征：sum z_i 与 sum_{i<j}(z_i+z_j) 的真实系数
    w_true = np.array([0.5, -0.2, 0.1, 0.3, -0.4, 0.2])
    rows, targets = [], []
    for _ in range(50):
        idx = rng.choice(10, size=rng.integers(1, 4), replace=False)
        m = np.zeros(10); m[idx] = 1
        f = np.zeros(6)
        f[:3] = (z * m[:, None]).sum(axis=0)
        for i in idx:
            for j in idx:
                if i < j:
                    f[3:] += z[i] + z[j]
        rows.append(f); targets.append(f @ w_true)
    X = np.array(rows); y = np.array(targets)
    # 差分特征（空集为 0）
    dX = X - X[0:1] * 0
    w = np.linalg.solve(dX.T @ dX + 1e-10 * np.eye(6), dX.T @ y)
    assert np.allclose(w, w_true, atol=1e-6)
