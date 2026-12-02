"""方案 C1 的缓存与模型自检。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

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
    paths = sorted((ROOT / "reports").glob("09_set_cache_full_*.npz"))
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
    from qe.sets_scaling import fit_label_scale, from_scaled

    torch.manual_seed(0)
    z = torch.randn(1, 10, 16)
    ctx = torch.randn(1, 3)
    empty = torch.zeros(1, 10)
    scale = fit_label_scale((torch.randn(40) * 0.3 + 0.5).numpy())
    for model in (DeepSets(16, 3, 32), AdditiveSet(16, 3, 32)):
        model.eval()
        with torch.no_grad():
            out = from_scaled(model(z, ctx, empty), scale)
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


def test_ridge_pipeline_empty_zero_and_recovery() -> None:
    """走生产流程：特征构造→缩放→拟合→预测；空集为 0，且能恢复非零均值效用。"""
    from qe.set_ridge import fit_ridge, predict, set_features

    rng = np.random.default_rng(2)
    n, f = 8, 2
    z = rng.normal(size=(n, f))
    rows = [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [1, 0, 0, 0, 1, 1, 0, 0],
        [0, 1, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 1, 0, 1, 1],
    ]
    masks = np.array(rows, dtype=bool)
    ctx = np.array([0.3, -0.2, 1.1])
    X = set_features(z, masks, ctx)

    w_true = rng.normal(scale=0.5, size=X.shape[1])
    y = X @ w_true                                        # 空集标签严格为 0
    assert abs(float(y.mean())) > 1e-3

    # 前 9 行拟合、后 2 行留出验证（含空集与单点/二元/三元集合）
    model = fit_ridge(X[:9], y[:9], alpha=1e-10)
    pred = predict(X, model)

    assert abs(float(pred[0])) < 1e-8
    assert np.allclose(pred, y, atol=1e-6)


def test_deepset_end_to_end_scaling_keeps_empty_zero() -> None:
    """接通生产缩放接口：to_scaled → 模型 → from_scaled，空集仍为 0。"""
    torch = pytest.importorskip("torch")
    from qe.sets_model import AdditiveSet, DeepSets
    from qe.sets_scaling import fit_label_scale, from_scaled, to_scaled

    torch.manual_seed(0)
    y = torch.randn(50) * 0.3 + 0.4
    scale = fit_label_scale(y.numpy())
    z = torch.randn(1, 10, 16)
    c = torch.randn(1, 3)
    empty = torch.zeros(1, 10)
    for model in (DeepSets(16, 3, 32), AdditiveSet(16, 3, 32)):
        model.eval()
        with torch.no_grad():
            out = from_scaled(model(z, c, empty), scale)
            assert abs(float(out)) < 1e-6
    assert abs(float(to_scaled(y, scale).mean())) > 0.1
