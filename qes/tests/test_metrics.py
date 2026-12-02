"""评价指标测试：固定评价域、固定分母全网络误差、覆盖度字段。"""

from __future__ import annotations

import numpy as np
import pytest

from qe.metrics import fixed_domain_mae, trajectory_metrics
from qe.select import select_random

SCALER = {"mode": "global", "mean": 0.0, "std": 1.0}


def test_fixed_domain_mae_uses_domain_only() -> None:
    pred = np.array([1.0, 2.0, 3.0])
    truth = np.array([0.0, 0.0, 0.0])
    domain = np.array([True, True, False])
    assert fixed_domain_mae(pred, truth, domain) == pytest.approx(1.5)
    assert fixed_domain_mae(pred, truth, np.zeros(3, dtype=bool)) is None


def test_metrics_fixed_denominator_and_outage_fields() -> None:
    valid = np.array(
        [
            [True, True, True, True],
            [False, False, False, False],  # 全网掉线
            [True, True, True, True],
        ]
    )
    observed = np.array(
        [
            [True, False, False, False],
            [False, False, False, False],
            [True, True, False, False],
        ]
    )
    truth = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [np.nan, np.nan, np.nan, np.nan],
            [5.0, 6.0, 7.0, 8.0],
        ]
    )
    estimates = np.zeros((3, 4))  # mean=0, std=1 → 预测值全为 0

    m = trajectory_metrics(estimates, truth, valid, observed, SCALER)

    # 未观测评价单元：step0 的 1/2/3 号 + step2 的 2/3 号，共 5 个
    assert m.n_cells == 5
    assert m.mae == pytest.approx((2 + 3 + 4 + 7 + 8) / 5)
    # 固定分母：分母是全部 8 个有效单元，被观测节点误差记 0
    assert m.n_valid_cells == 8
    assert m.network_fixed_mae == pytest.approx(24 / 8)
    # 旧口径：把已观测节点的平滑误差也算进去
    assert m.network_smoothed_mae == pytest.approx(36 / 8)

    assert m.full_outage_steps == 1
    assert m.full_outage_rate == pytest.approx(1 / 3)
    assert m.steps_with_cells == 2
    assert m.per_node_cells.tolist() == [0, 1, 2, 2]
    assert m.per_node_min == 0
    assert m.per_node_nonzero_min == 1
    assert m.zero_eval_nodes == 1


def test_replacement_ratio_normalises_by_budget() -> None:
    masks = np.zeros((2, 4), dtype=bool)
    masks[0, 0] = True
    masks[1, 1] = True
    result = select_random(2, 4, 1, seed=0)  # 仅用于取 helper 的掩码结构
    result.masks = masks
    # 换掉 1 个，K=1 → 2K=2
    assert result.replacement_ratio() == pytest.approx(1.0)
    # 分母固定为 N=4
    assert result.switch_rate() == pytest.approx(0.5)


def test_replacement_ratio_static_is_zero() -> None:
    masks = np.zeros((5, 6), dtype=bool)
    masks[:, :3] = True
    result = select_random(5, 6, 3, seed=0)
    result.masks = masks
    assert result.replacement_ratio() == 0.0
    assert result.switch_rate() == 0.0
