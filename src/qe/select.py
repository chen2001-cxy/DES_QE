"""三种因果选择基线。

共同约束（来自问题定义第 5 节）：
- 只能使用历史观测、历史掩码、固定图、预算与当前可用性；
- 决策时不读取当前未选节点的真值；
- 同一预算下所有方法都精确选 K 个节点。

实现对每条规则都做成了"逐时刻产生掩码"的形式，便于统一评价与审计。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SelectionResult:
    """一条选择轨迹。"""

    name: str
    masks: np.ndarray  # (T, N) bool
    meta: dict

    def switch_rate(self) -> float:
        """相邻时刻集合变化的平均比例 |S_t Δ S_{t-1}| / N（分母固定，不可跨预算比较）。"""
        if self.masks.shape[0] < 2:
            return 0.0
        changed = np.logical_xor(self.masks[1:], self.masks[:-1]).sum(axis=1)
        return float(changed.mean() / self.masks.shape[1])

    def replacement_ratio(self) -> float:
        """相邻时刻被替换的**预算比例** |S_t Δ S_{t-1}| / (2K)。

        分母随预算变化，因此可以跨预算比较"每轮换掉多少比例的预算"。
        """
        if self.masks.shape[0] < 2:
            return 0.0
        changed = np.logical_xor(self.masks[1:], self.masks[:-1]).sum(axis=1)
        k = self.masks.sum(axis=1)
        denom = 2.0 * np.maximum(k[1:], 1)
        return float((changed / denom).mean())


def budget_size(fraction: float, n_nodes: int) -> int:
    """预算比例 → 节点数（四舍五入，至少 1 个）。"""
    return max(1, int(round(fraction * n_nodes)))


# --------------------------------------------------------------------- Random
def select_random(n_steps: int, n_nodes: int, k: int, seed: int) -> SelectionResult:
    """每步独立均匀抽 K 个节点（允许跨时刻变化）。"""
    rng = np.random.default_rng(seed)
    masks = np.zeros((n_steps, n_nodes), dtype=bool)
    for t in range(n_steps):
        masks[t, rng.choice(n_nodes, size=k, replace=False)] = True
    return SelectionResult(name="random", masks=masks, meta={"seed": int(seed), "k": int(k)})


# ---------------------------------------------------------------------- Top-K
def train_variability(values: np.ndarray, valid: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """训练段每节点的平均绝对一阶差分，作为静态重要性得分。

    只使用训练段，且只使用相邻两步都有效的对；不读取验证/测试段。
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    block = values[steps]
    block_valid = valid[steps]
    diff = np.abs(np.diff(block, axis=0))
    pair_valid = block_valid[1:] & block_valid[:-1]
    counts = pair_valid.sum(axis=0)
    sums = np.where(pair_valid, diff, 0.0).sum(axis=0)
    scores = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return scores


def select_topk(scores: np.ndarray, k: int, n_steps: int) -> SelectionResult:
    """按静态得分取前 K 个节点，整段固定不变。"""
    order = np.argsort(np.asarray(scores))[::-1][:k]
    masks = np.zeros((n_steps, len(scores)), dtype=bool)
    masks[:, order] = True
    return SelectionResult(
        name="topk",
        masks=masks,
        meta={"k": int(k), "selected": [int(i) for i in order]},
    )


# --------------------------------------------------------------------- Greedy
def activity_init(values: np.ndarray, valid: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """训练段每节点平均绝对一阶差分：在线活动度的初值。"""
    return train_variability(values, valid, steps)


def activity_online(
    values: np.ndarray,
    valid: np.ndarray,
    observed: np.ndarray,
    init: np.ndarray,
    rho: float = 0.9,
) -> np.ndarray:
    """因果活动度：第 t 步的值只由 t 之前的观测更新。

    返回 (T, N)，``activity[t]`` 是"在看到 t 时刻任何观测之前"的状态。
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    observed = np.asarray(observed, dtype=bool)
    steps, n_nodes = values.shape

    activity = np.empty((steps, n_nodes), dtype=np.float64)
    state = np.asarray(init, dtype=np.float64).copy()
    last = np.zeros(n_nodes, dtype=np.float64)
    has_last = np.zeros(n_nodes, dtype=bool)

    for t in range(steps):
        activity[t] = state
        m = observed[t] & valid[t]
        if m.any():
            diff = np.zeros(n_nodes)
            updatable = m & has_last
            diff[updatable] = np.abs(values[t, updatable] - last[updatable])
            state = np.where(updatable, rho * state + (1.0 - rho) * diff, state)
            last[m] = values[t, m]
            has_last |= m
    return activity


def change_magnitude(value: float, last_value: float, gap: int, mode: str) -> float:
    """观测变化量。

    ``mode``：
    - ``raw``                 ：原始绝对差（旧口径；多步间隔会把累积变化算进来）
    - ``interval_normalized`` ：绝对差 / 间隔步数（换算成"每步变化"）
    """
    diff = abs(float(value) - float(last_value))
    if mode == "interval_normalized":
        return diff / max(int(gap), 1)
    if mode == "raw":
        return diff
    raise ValueError(f"未知变化口径 {mode!r}，可选 raw / interval_normalized")


def _greedy_pick(
    sigma: np.ndarray,
    diag: np.ndarray,
    weights: np.ndarray,
    k: int,
    observation_weight: float,
    forbidden: np.ndarray | None = None,
) -> list[int]:
    """在固定先验协方差上做 K 步 A-最优贪心（带权重）。"""
    n_nodes = sigma.shape[0]
    chosen: list[int] = []
    blocked = np.zeros(n_nodes, dtype=bool)
    if forbidden is not None:
        blocked |= np.asarray(forbidden, dtype=bool)

    for _ in range(k):
        # gain_i = w * Σ_j a_j Σ_ji² / (1 + w Σ_ii)
        gain = observation_weight * ((sigma**2).T @ weights) / (1.0 + observation_weight * diag)
        gain[blocked] = -np.inf
        if not np.isfinite(gain).any():
            break
        pick = int(np.argmax(gain))
        chosen.append(pick)
        blocked[pick] = True

        s = sigma[:, pick].copy()
        denom = 1.0 + observation_weight * diag[pick]
        sigma -= observation_weight * np.outer(s, s) / denom
        diag -= observation_weight * s**2 / denom
    return chosen


def select_greedy_static(
    laplacian: np.ndarray,
    alpha: float,
    beta: float,
    k: int,
    n_steps: int,
) -> SelectionResult:
    """教科书式 A-最优设计：在冻结平滑器的先验协方差上贪心一次，整段固定。

    观测带来的精度增量为 w = 1 - β（与重建器目标函数一致）。
    """
    n_nodes = laplacian.shape[0]
    prior = alpha * np.asarray(laplacian, dtype=np.float64) + beta * np.eye(n_nodes)
    sigma = np.linalg.inv(prior)
    diag = np.diag(sigma).copy()
    weights = np.ones(n_nodes)
    chosen = _greedy_pick(sigma, diag, weights, k, observation_weight=1.0 - beta)

    masks = np.zeros((n_steps, n_nodes), dtype=bool)
    masks[:, chosen] = True
    return SelectionResult(
        name="greedy_static",
        masks=masks,
        meta={"k": int(k), "selected": [int(i) for i in chosen], "mode": "static_a_optimal"},
    )


def select_greedy_online(
    laplacian: np.ndarray,
    alpha: float,
    beta: float,
    k: int,
    values: np.ndarray,
    valid: np.ndarray,
    variability: np.ndarray,
    gamma: float = 0.9,
    rho: float = 0.9,
    mode: str = "staleness",
    variability_mode: str = "fixed",
) -> SelectionResult:
    """动态贪心：每步按"节点误差有多值得压低"重新加权 A-最优边际增益。

    权重 = 变异性 × (1 - γ^age)。``age`` 是该节点距上次被本方法观测的步数，
    ``γ`` 与重建器 blend 先验保持一致。

    ``variability_mode``（对应审查 3.2）：

    - ``fixed``（主线）：始终使用训练段的每步平均变异性，**不**在线更新。
      好处是与陈旧度因子解耦，不会把"很久没观测累积的变化"重复计入。
    - ``interval_normalized``：在线更新，但把两次观测的差值除以间隔步数，
      换算成"每步变化"后再做 EWMA。
    - ``raw``（旧口径，仅作对照）：直接使用未归一化的多步差分。
    """
    if mode not in ("staleness", "activity"):
        raise ValueError(f"未知贪心权重 {mode!r}")
    if variability_mode not in ("fixed", "interval_normalized", "raw"):
        raise ValueError(f"未知变异性口径 {variability_mode!r}")

    n_nodes = laplacian.shape[0]
    steps = values.shape[0]
    prior_matrix = alpha * np.asarray(laplacian, dtype=np.float64) + beta * np.eye(n_nodes)
    base = np.linalg.inv(prior_matrix)
    base_diag = np.diag(base).copy()
    observation_weight = 1.0 - beta

    masks = np.zeros((steps, n_nodes), dtype=bool)
    state = np.asarray(variability, dtype=np.float64).copy()
    last_value = np.zeros(n_nodes, dtype=np.float64)
    last_step = np.full(n_nodes, -1, dtype=np.int64)
    has_last = np.zeros(n_nodes, dtype=bool)
    age = np.full(n_nodes, 1000.0, dtype=np.float64)

    for t in range(steps):
        weights = state * (1.0 - gamma ** np.minimum(age, 1000.0)) if mode == "staleness" else state
        if weights.sum() <= 0:
            weights = np.ones(n_nodes)
        chosen = _greedy_pick(
            base.copy(), base_diag.copy(), weights, k, observation_weight=observation_weight
        )
        masks[t, chosen] = True

        # 状态更新只使用当前已发生的观测。
        m = masks[t] & valid[t]
        if m.any():
            if variability_mode != "fixed":
                updatable = m & has_last
                if updatable.any():
                    idx = np.flatnonzero(updatable)
                    changes = np.array(
                        [
                            change_magnitude(
                                values[t, i], last_value[i], int(t - last_step[i]), variability_mode
                            )
                            for i in idx
                        ]
                    )
                    state[updatable] = rho * state[updatable] + (1.0 - rho) * changes
            last_value[m] = values[t, m]
            last_step[m] = t
            has_last |= m
        age = np.where(m, 0.0, age + 1.0)

    return SelectionResult(
        name=f"greedy_{mode}",
        masks=masks,
        meta={"k": int(k), "mode": mode, "gamma": gamma, "rho": rho, "variability_mode": variability_mode},
    )
