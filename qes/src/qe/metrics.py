"""评价指标：固定评价域 + 覆盖度 + 两种"全网络"口径。

依据 2026-11-12 的代码审查（docs/05-GPT检查回复-11.13.md）：

1. 未观测节点 MAE/RMSE 仍然报告，但它的**评价集合会随选择变化**，不能作为唯一指标；
2. 主排名用**固定分母的全网络任务损失**：分母是全部原始有效单元，被观测节点的误差记 0
   （"传感器读数即真值"）；
3. 原来把已观测节点平滑误差也算进去的口径改名为"平滑后全节点 MAE"，只作诊断；
4. 覆盖度必须显式落盘：全网掉线步数/比例、零评价节点数、非零最小覆盖、逐节点评价次数。

阅读提示
--------
- 误差必须在原始速度单位上算（单位待核验；第一阶段内部按 km/h 标注）：先 `denormalize`，再进 MAE/RMSE。
- `fixed_domain_task_mae` 是主指标：分母是"原始有效单元总数"，与选谁无关；
  已观测单元的误差记 0，但仍保留在分母里 —— 这样不同方法才可比。
- `fixed_domain_mae` 不把已观测记 0，用于次指标或固定局部域。
- 某步若没有任何有效真值，函数返回 None（调用方应跳过该步，不要当成 0）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrajectoryMetrics:
    """一条轨迹的误差与覆盖度汇总。"""

    mae: float                      # 未观测节点 MAE（评价集合随 S 变化）
    rmse: float                     # 未观测节点 RMSE
    network_fixed_mae: float        # 固定分母全网络 MAE：观测节点误差记 0
    network_smoothed_mae: float     # 平滑后全节点 MAE：观测节点误差照算（旧口径）
    n_cells: int                    # 未观测且有效的评价单元数
    n_valid_cells: int              # 全部原始有效单元数（固定分母）
    full_outage_steps: int          # 全网掉线（无任何有效单元）的时间步数
    full_outage_rate: float         # 掉线步数 / 总步数
    steps_with_cells: int           # 至少有一个评价单元的时间步数
    per_node_min: int               # 逐节点评价次数的最小值（含 0）
    per_node_nonzero_min: int       # 评价次数 > 0 的节点中的最小值
    per_node_median: int            # 逐节点评价次数的中位数
    zero_eval_nodes: int            # 从未进入未观测评价的节点数
    per_node_cells: np.ndarray
    per_step_mae: np.ndarray
    per_step_network_fixed_mae: np.ndarray
    per_step_valid_cells: np.ndarray
    per_step_rmse: np.ndarray
    per_step_cells: np.ndarray

    def as_dict(self) -> dict:
        return {
            "mae": round(float(self.mae), 6),
            "rmse": round(float(self.rmse), 6),
            "network_fixed_mae": round(float(self.network_fixed_mae), 6),
            "network_smoothed_mae": round(float(self.network_smoothed_mae), 6),
            "n_cells": int(self.n_cells),
            "n_valid_cells": int(self.n_valid_cells),
            "full_outage_steps": int(self.full_outage_steps),
            "full_outage_rate": round(float(self.full_outage_rate), 6),
            "steps": int(self.per_step_mae.size),
            "steps_with_cells": int(self.steps_with_cells),
            "per_node_min": int(self.per_node_min),
            "per_node_nonzero_min": int(self.per_node_nonzero_min),
            "per_node_median": int(self.per_node_median),
            "zero_eval_nodes": int(self.zero_eval_nodes),
        }


def denormalize(estimates: np.ndarray, scaler: dict) -> np.ndarray:
    """标准化空间 → 原始速度值（单位待核验），支持 global / hybrid 两种口径。"""
    estimates = np.asarray(estimates, dtype=np.float64)
    if scaler.get("mode") == "hybrid":
        node_mean = np.asarray(scaler["node_mean"], dtype=np.float64)
        return estimates * float(scaler["global_std"]) + node_mean
    return estimates * scaler["std"] + scaler["mean"]


def trajectory_metrics(
    estimates: np.ndarray,
    values_raw: np.ndarray,
    valid: np.ndarray,
    observed: np.ndarray,
    scaler: dict,
) -> TrajectoryMetrics:
    """未观测节点误差 + 固定分母全网络误差 + 覆盖度。

    estimates : (T, N) 标准化空间
    values_raw: (T, N) 原始单位，缺失为 NaN
    valid     : (T, N) 原始有效掩码
    observed  : (T, N) 本轮观测掩码
    """
    pred = denormalize(estimates, scaler)
    truth = np.asarray(values_raw, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    observed = np.asarray(observed, dtype=bool)

    err = np.abs(pred - truth)
    sq = (pred - truth) ** 2

    miss = valid & ~observed
    n_cells = int(miss.sum())
    n_valid_cells = int(valid.sum())
    if n_cells == 0:
        raise ValueError("没有可评价的未观测单元")

    mae = float(err[miss].mean())
    rmse = float(np.sqrt(sq[miss].mean()))

    # 固定分母：分母始终是全部有效单元，被观测节点误差记 0。
    network_fixed_mae = float(np.where(miss, err, 0.0).sum() / max(n_valid_cells, 1))
    # 旧口径：把已观测节点平滑后的误差也算进去。
    network_smoothed_mae = float(err[valid].mean())

    per_node_cells = miss.sum(axis=0)
    per_step_cells = miss.sum(axis=1)
    per_step_valid_cells = valid.sum(axis=1)
    step_has_valid = valid.any(axis=1)
    full_outage_steps = int((~step_has_valid).sum())

    safe_cells = np.maximum(per_step_cells, 1)
    per_step_mae = np.where(miss, err, 0.0).sum(axis=1) / safe_cells
    per_step_rmse = np.sqrt(np.where(miss, sq, 0.0).sum(axis=1) / safe_cells)
    per_step_mae[per_step_cells == 0] = np.nan
    per_step_rmse[per_step_cells == 0] = np.nan

    # 正式统计用的逐时刻固定分母指标：分母是当步全部有效单元，被观测节点误差记 0。
    fixed_numerator = np.where(miss, err, 0.0).sum(axis=1)
    per_step_network_fixed_mae = fixed_numerator / np.maximum(per_step_valid_cells, 1)
    per_step_network_fixed_mae[per_step_valid_cells == 0] = np.nan

    nonzero = per_node_cells[per_node_cells > 0]
    return TrajectoryMetrics(
        mae=mae,
        rmse=rmse,
        network_fixed_mae=network_fixed_mae,
        network_smoothed_mae=network_smoothed_mae,
        n_cells=n_cells,
        n_valid_cells=n_valid_cells,
        full_outage_steps=full_outage_steps,
        full_outage_rate=float(full_outage_steps / max(valid.shape[0], 1)),
        steps_with_cells=int((per_step_cells > 0).sum()),
        per_node_min=int(per_node_cells.min()),
        per_node_nonzero_min=int(nonzero.min()) if nonzero.size else 0,
        per_node_median=int(np.median(per_node_cells)),
        zero_eval_nodes=int((per_node_cells == 0).sum()),
        per_node_cells=per_node_cells,
        per_step_mae=per_step_mae,
        per_step_rmse=per_step_rmse,
        per_step_cells=per_step_cells,
        per_step_network_fixed_mae=per_step_network_fixed_mae,
        per_step_valid_cells=per_step_valid_cells,
    )


def fixed_domain_mae(
    prediction: np.ndarray,
    truth: np.ndarray,
    domain: np.ndarray,
) -> float | None:
    """固定评价域上的单步 MAE（高阶效用分析专用）。

    ``domain`` 是**固定**的布尔掩码，不随当前选择集合变化；被观测节点若不在域内，
    自然不会进入评价。这样"加入一个传感器"只产生一种效应：改善域内其他节点的重建，
    不会同时把该节点从评价集合里删掉。

    返回 None 表示该步在域内没有可评价的真值。
    """
    domain = np.asarray(domain, dtype=bool)
    mask = domain & np.isfinite(truth)
    if not mask.any():
        return None
    return float(np.abs(np.asarray(prediction, dtype=np.float64) - truth)[mask].mean())


def fixed_domain_task_mae(
    prediction: np.ndarray,
    truth: np.ndarray,
    domain: np.ndarray,
    selected: np.ndarray,
) -> float | None:
    """固定评价域上的**完整任务**单步 MAE。

    与 ``fixed_domain_mae`` 的区别：域内被选中的节点视为已获得真值，误差记 0，
    但**分母仍包含它们**。这样"加入一个传感器"不会改变评价集合的大小，
    只改变误差分子，才能把该传感器的贡献解释为任务效用。

    domain / selected 都是固定或当步的 0/1 掩码；返回 None 表示域内没有有效真值。
    """
    domain = np.asarray(domain, dtype=bool)
    selected = np.asarray(selected, dtype=bool)
    mask = domain & np.isfinite(truth)
    denom = int(mask.sum())
    if denom == 0:
        return None
    err = np.abs(np.asarray(prediction, dtype=np.float64) - truth)
    numerator = float(np.where(mask & ~selected, err, 0.0).sum())
    return numerator / denom
