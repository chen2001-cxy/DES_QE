"""数据协议的不变量测试。

单元测试覆盖纯函数；集成测试直接读取 data_processed/ 下的产物，
缺少产物时自动跳过，因此 clone 后先跑 02 再跑 pytest。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qe import graph as qe_graph
from qe.splits import (
    apply_scaler,
    evaluation_mask,
    fit_global_scaler,
    fit_hybrid_scaler,
    inverse_scaler,
    make_day_aligned_split,
    make_time_split,
    observation_mask,
    original_valid_mask,
)

ROOT = Path(__file__).resolve().parents[1]

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()
PROCESSED = ROOT / "data_processed" / "metr_la"


# --------------------------------------------------------------------- 划分
def test_time_split_is_contiguous_and_covers_all_steps() -> None:
    split = make_time_split(34272)
    assert (split.train.start, split.train.stop) == (0, 23990)
    assert (split.val.start, split.val.stop) == (23990, 27417)
    assert (split.test.start, split.test.stop) == (27417, 34272)
    split.check()


def test_time_split_rejects_invalid_ratios() -> None:
    with pytest.raises(ValueError):
        make_time_split(100, (0.7, 0.1, 0.3))
    with pytest.raises(ValueError):
        make_time_split(2)


# --------------------------------------------------------------- 掩码与标准化
def test_valid_mask_treats_sentinel_and_nan_as_missing() -> None:
    values = np.array([[0.0, 1.0, np.nan], [2.0, np.inf, 3.0]])
    mask = original_valid_mask(values, sentinel=0.0)
    assert mask.tolist() == [[False, True, False], [True, False, True]]


def test_scaler_only_sees_values_inside_mask() -> None:
    values = np.array([[1.0], [2.0], [1000.0]])
    mask = np.array([[True], [True], [False]])
    scaler = fit_global_scaler(values, mask)
    assert scaler["mean"] == pytest.approx(1.5)
    assert scaler["std"] == pytest.approx(0.5)
    assert scaler["n_values"] == 2

    scaled = apply_scaler(values, mask, scaler)
    assert scaled[2, 0] == 0.0  # 掩码外不参与，也不写脏值
    assert scaled.dtype == np.float32


def test_evaluation_mask_excludes_observed_and_invalid() -> None:
    valid = np.array([True, True, False, True])
    observed = np.array([False, True, False, False])
    assert evaluation_mask(valid, observed).tolist() == [True, False, False, True]


def test_observation_mask_rejects_out_of_range() -> None:
    with pytest.raises(IndexError):
        observation_mask(np.array([0, 5]), n_nodes=5)


# ------------------------------------------------------------------- 图结构
def test_symmetrize_max_is_symmetric() -> None:
    adj = np.array([[1.0, 0.0], [0.5, 1.0]])
    sym = qe_graph.symmetrize(adj, "max")
    assert np.array_equal(sym, np.array([[1.0, 0.5], [0.5, 1.0]]))


def test_fallback_edges_only_touch_isolated_node() -> None:
    adj = np.zeros((4, 4))
    adj[0, 1] = adj[1, 0] = 1.0
    adj[1, 2] = adj[2, 1] = 1.0
    coords = (np.array([0.0, 0.01, 0.02, 0.03]), np.array([0.0, 0.01, 0.02, 0.03]))
    out, added = qe_graph.attach_fallback_edges(adj, coords, np.array([3]), k=2, weight=0.1)
    assert len(added) == 2
    assert out[3, 2] == pytest.approx(0.1)
    assert out[2, 3] == pytest.approx(0.1)
    assert np.allclose(out[:3, :3], adj[:3, :3])  # 非孤立区域未被改动
    assert qe_graph.components(out)[0] == 1


# ------------------------------------------------------------------- 集成
@pytest.mark.skipif(not (PROCESSED / "dataset.npz").exists(), reason="缺少预处理产物")
def test_processed_artifacts_are_consistent() -> None:
    from qe.data import load_dataset

    ds = load_dataset("metr-la", root=ROOT)
    assert ds.n_steps == 34272 and ds.n_nodes == 207
    assert len(ds.node_ids) == ds.n_nodes
    assert ds.split.bounds() == {"train": [0, 23990], "val": [23990, 27417], "test": [27417, 34272]}

    # 划分边界处的时间必须连续且不重叠
    assert ds.timestamps[ds.split.train.stop - 1] < ds.timestamps[ds.split.val.start]
    assert ds.timestamps[ds.split.val.stop - 1] < ds.timestamps[ds.split.test.start]

    # 标准化只来自训练段
    assert ds.scaler["n_values"] == int(ds.valid_mask[ds.split.train].sum())

    # 图：对称、连通、无孤立
    assert np.allclose(ds.adj, ds.adj.T)
    assert int(qe_graph.components(ds.adj_noloop)[0]) == 1
    assert np.all(ds.adj_noloop.sum(axis=1) > 0)

    # 掩码：缺失位置既不可能是真值，也不会进入评价
    assert np.isnan(ds.values_raw[~ds.valid_mask]).all()
    assert np.all(ds.values[~ds.valid_mask] == 0.0)
    eval_mask = ds.evaluate_mask(np.zeros_like(ds.valid_mask), "test")
    assert np.array_equal(eval_mask, ds.valid_mask[ds.split.test])


@pytest.mark.skipif(not (PROCESSED / "dataset.npz").exists(), reason="缺少预处理产物")
def test_test_split_is_never_used_for_statistics() -> None:
    from qe.data import load_dataset

    ds = load_dataset("metr-la", root=ROOT)
    train_sample = ds.values[ds.split.train][ds.valid_mask[ds.split.train]]
    assert abs(float(train_sample.mean())) < 1e-4
    assert abs(float(train_sample.std()) - 1.0) < 1e-3
    # 测试段缺失率明显更高，若误用测试段参与标准化，均值会被拉偏
    assert ds.missing_rate("test") > ds.missing_rate("train")


# ------------------------------------------------------- 协议 v2 的两个分支
def test_day_aligned_split_matches_83_12_24() -> None:
    split = make_day_aligned_split(34272, 288)
    assert split.bounds() == {"train": [0, 23904], "val": [23904, 27360], "test": [27360, 34272]}
    split.check()
    # 每个边界都是整日
    assert (split.train.stop - split.train.start) % 288 == 0
    assert (split.val.stop - split.val.start) % 288 == 0


def test_day_aligned_split_rejects_short_series() -> None:
    with pytest.raises(ValueError):
        make_day_aligned_split(400, 288)


def test_hybrid_scaler_centers_each_node_and_roundtrips() -> None:
    # 两列均值差 100，但波动完全相同；混合标准化后应当都居中且尺度一致
    values = np.array([[1.0, 101.0], [3.0, 103.0], [5.0, 105.0]])
    valid = np.ones_like(values, dtype=bool)
    scaler = fit_hybrid_scaler(values, valid)
    scaled = apply_scaler(values, valid, scaler)

    assert np.allclose(scaled[:, 0].mean(), 0.0, atol=1e-9)
    assert np.allclose(scaled[:, 1].mean(), 0.0, atol=1e-9)
    # 节点间相对波动被保留：两列 z 的标准差之比 == 原始标准差之比
    assert np.isclose(scaled[:, 0].std(), scaled[:, 1].std())

    back = inverse_scaler(scaled, scaler)
    assert np.allclose(back, values, atol=1e-5)


@pytest.mark.skipif(not (ROOT / "data_processed" / "metr_la_v2" / "dataset.npz").exists(), reason="缺少 v2 产物")
def test_v2_artifacts_are_day_aligned_and_hybrid() -> None:
    from qe.data import load_dataset

    ds = load_dataset("metr-la", root=ROOT, processed_dir=str(ROOT / "data_processed" / "metr_la_v2"))
    assert ds.split.bounds() == {"train": [0, 23904], "val": [23904, 27360], "test": [27360, 34272]}
    assert ds.scaler["mode"] == "hybrid"
    assert len(ds.scaler["node_mean"]) == ds.n_nodes
    # 训练段逐节点均值≈0
    block = ds.values[ds.split.train]
    mask = ds.valid_mask[ds.split.train]
    means = [block[mask[:, i], i].mean() for i in range(ds.n_nodes) if mask[:, i].any()]
    assert max(abs(m) for m in means) < 1e-4
