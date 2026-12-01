"""三种因果选择基线。

共同约束（来自问题定义第 5 节）：
- 只能使用历史观测、历史掩码、固定图、预算与当前可用性；
- 决策时不读取当前未选节点的真值；
- 同一预算下所有方法都精确选 K 个节点。

实现对每条规则都做成了"逐时刻产生掩码"的形式，便于统一评价与审计。

阅读提示
--------
- 所有选择器只返回 (T, N) 的 bool mask，不返回重建结果；重建统一由 recon 完成。
- 选择只允许使用历史信息：训练统计量、历史观测、历史掩码。不要传入当前时刻真值。
- 动态 Greedy 的权重 = 变异性 × (1 - γ^age)：age 越大（越久没看）权重越高；
  变异性取训练段固定值，与陈旧度解耦，避免"久未观测"被重复计入。
- `_greedy_pick` 在固定先验协方差上做 A-最优：每次选边际方差下降最大的节点。
"""

from __future__ import annotations

import time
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


def select_greedy_ranking(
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
    record_timings: bool = False,
) -> SelectionResult:
    """α = 0 时 ``select_greedy_online`` 的等价直接排序实现（检查点 E-1）。

    数学上，α=0 使先验协方差为 β⁻¹I，K 步 A-最优增益退化为同一正系数乘以
    ``weights = 变异性 × (1 − γ^min(age,1000))``，因此每步只需按 weights 降序取前 K。
    本函数保留与旧实现相同的状态语义（并列取最小索引、全零回退、缺失观测不重置 age）。

    注意：这是**实现层面的等价**，是否逐位一致必须由全轨迹掩码核验（E-2）判定，
    不能由数学推导直接假定。
    """
    for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if not np.isfinite(value):
            raise ValueError(f"{name} 必须是有限值，收到 {value!r}")
    if alpha != 0:
        raise ValueError(f"select_greedy_ranking 只适用于 α=0，收到 α={alpha}")
    if not (0.0 < beta < 1.0):
        raise ValueError(f"β 必须满足 0 < β < 1，收到 β={beta}")
    if not (0.0 < gamma < 1.0):
        raise ValueError(f"γ 必须满足 0 < γ < 1，收到 γ={gamma}")
    if mode != "staleness":
        raise ValueError(f"本轮只支持 staleness 模式，收到 mode={mode!r}")

    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    variability = np.asarray(variability, dtype=np.float64)
    if values.ndim != 2 or valid.shape != values.shape:
        raise ValueError("values / valid 必须是同一形状的二维数组")
    steps, n_nodes = values.shape
    if np.asarray(laplacian).shape != (n_nodes, n_nodes):
        raise ValueError("laplacian 形状与节点数不一致")
    if variability.shape != (n_nodes,):
        raise ValueError("variability 长度必须等于节点数")
    if not np.all(np.isfinite(variability)):
        raise ValueError("variability 必须全部有限")
    if (variability < 0).any():
        raise ValueError("variability 不能为负")
    if not isinstance(k, (int, np.integer)) or not (1 <= k <= n_nodes):
        raise ValueError(f"K 必须是 [1, {n_nodes}] 内的整数，收到 {k!r}")

    masks = np.zeros((steps, n_nodes), dtype=bool)
    per_step = np.zeros(steps, dtype=np.float64) if record_timings else None
    age = np.full(n_nodes, 1000.0, dtype=np.float64)

    # 复现旧实现的初始化与增益表达式：α=0 时先验为 βI，逆为 β⁻¹I；
    # 这里保留同一次求逆，使 diag / diag² 的浮点值与旧实现完全一致。
    base = np.linalg.inv(beta * np.eye(n_nodes))
    base_diag = np.diag(base).copy()
    base_diag_sq = base_diag**2
    observation_weight = 1.0 - beta
    gain_denom = 1.0 + observation_weight * base_diag

    for t in range(steps):
        t_step = time.perf_counter() if record_timings else 0.0
        weights = variability * (1.0 - gamma ** np.minimum(age, 1000.0))
        if weights.sum() <= 0:
            weights = np.ones(n_nodes)
        # 按旧实现的增益排序（而不是原始 weights）：近并列值在浮点上可能与旧实现一致。
        gain = observation_weight * (base_diag_sq * weights) / gain_denom
        # 稳定降序：并列时保持原索引升序，对应旧实现 argmax 取首个最大。
        order = np.argsort(-gain, kind="stable")[:k]
        masks[t, order] = True
        m = masks[t] & valid[t]
        age = np.where(m, 0.0, age + 1.0)
        if record_timings:
            per_step[t] = time.perf_counter() - t_step

    meta = {
        "k": int(k),
        "mode": mode,
        "gamma": gamma,
        "rho": rho,
        "equivalent_to": "greedy_online",
        "basis": "alpha=0 direct ranking",
    }
    if record_timings:
        meta["per_step_seconds"] = per_step.tolist()
    return SelectionResult(name="greedy_ranking", masks=masks, meta=meta)


# --------------------------------------------------------------------- Greedy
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
    record_timings: bool = False,
) -> SelectionResult:
    """动态贪心：每步按"节点误差有多值得压低"重新加权 A-最优边际增益。

    权重 = 变异性 × (1 - γ^age)。``age`` 是该节点距上次被本方法观测的步数，
    ``γ`` 与重建器 blend 先验保持一致；变异性取训练段固定统计量，不进行在线更新。

    ``record_timings=True`` 时在 ``meta["per_step_seconds"]`` 里返回逐步耗时（秒），
    默认关闭，行为与计时开销均与原来一致。
    """
    if mode not in ("staleness", "activity"):
        raise ValueError(f"未知贪心权重 {mode!r}")

    n_nodes = laplacian.shape[0]
    steps = values.shape[0]
    prior_matrix = alpha * np.asarray(laplacian, dtype=np.float64) + beta * np.eye(n_nodes)
    base = np.linalg.inv(prior_matrix)
    base_diag = np.diag(base).copy()
    observation_weight = 1.0 - beta

    masks = np.zeros((steps, n_nodes), dtype=bool)
    per_step = np.zeros(steps, dtype=np.float64) if record_timings else None
    state = np.asarray(variability, dtype=np.float64).copy()
    last_value = np.zeros(n_nodes, dtype=np.float64)
    last_step = np.full(n_nodes, -1, dtype=np.int64)
    has_last = np.zeros(n_nodes, dtype=bool)
    age = np.full(n_nodes, 1000.0, dtype=np.float64)

    for t in range(steps):
        t_step = time.perf_counter() if record_timings else 0.0
        # 权重 = 变异性 × 陈旧度：age 越大越接近 1（越久没看越优先）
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
            last_value[m] = values[t, m]
            last_step[m] = t
            has_last |= m
        age = np.where(m, 0.0, age + 1.0)
        if record_timings:
            per_step[t] = time.perf_counter() - t_step

    meta = {"k": int(k), "mode": mode, "gamma": gamma, "rho": rho}
    if record_timings:
        meta["per_step_seconds"] = per_step.tolist()
    return SelectionResult(
        name=f"greedy_{mode}",
        masks=masks,
        meta=meta,
    )


def select_greedy_online_schedule(
    laplacian: np.ndarray,
    alpha: float,
    beta: float,
    k: int,
    values: np.ndarray,
    valid: np.ndarray,
    variability: np.ndarray,
    forced: np.ndarray | None = None,
    gamma: float = 0.9,
    mode: str = "staleness",
    record_timings: bool = False,
) -> SelectionResult:
    """动态贪心 + 可选强制掩码行：``forced[t].any()`` 时本步使用给定集合。

    与 ``select_greedy_online`` 的唯一差别：强制步不做 A-最优搜索，直接采用
    给定集合（每行必须恰好 K 个节点；全 False 行表示该步仍走动态贪心）。
    强制步与动态步共用同一个 ``age`` 状态：强制步实际读到的有效观测同样把
    ``age`` 归零、写入 last_value/last_step，因此恢复动态后下一时刻的权重
    反映的是强制时段真实发生的观测历史。

    用于"固定时段切换"参照：例如每天 00:00–05:59 强制 Top-K 或静态 Greedy，
    其余时间恢复动态 Greedy，并由同一条连续轨迹更新重建历史。
    """
    if mode not in ("staleness", "activity"):
        raise ValueError(f"未知贪心权重 {mode!r}")

    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    variability = np.asarray(variability, dtype=np.float64)
    if values.ndim != 2 or valid.shape != values.shape:
        raise ValueError("values / valid 必须是同一形状的二维数组")
    steps, n_nodes = values.shape
    if np.asarray(laplacian).shape != (n_nodes, n_nodes):
        raise ValueError("laplacian 形状与节点数不一致")
    if variability.shape != (n_nodes,):
        raise ValueError("variability 长度必须等于节点数")
    if not np.all(np.isfinite(variability)):
        raise ValueError("variability 必须全部有限")
    if (variability < 0).any():
        raise ValueError("variability 不能为负")
    if not isinstance(k, (int, np.integer)) or not (1 <= k <= n_nodes):
        raise ValueError(f"K 必须是 [1, {n_nodes}] 内的整数，收到 {k!r}")

    if forced is not None:
        forced = np.asarray(forced, dtype=bool)
        if forced.shape != (steps, n_nodes):
            raise ValueError(f"forced 形状应为 {(steps, n_nodes)}，收到 {forced.shape}")
        row_sums = forced.sum(axis=1)
        bad = (row_sums > 0) & (row_sums != k)
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            raise ValueError(f"forced 第 {first} 步有 {int(row_sums[first])} 个节点，应为 0 或 {k}")

    prior_matrix = alpha * np.asarray(laplacian, dtype=np.float64) + beta * np.eye(n_nodes)
    base = np.linalg.inv(prior_matrix)
    base_diag = np.diag(base).copy()
    observation_weight = 1.0 - beta

    masks = np.zeros((steps, n_nodes), dtype=bool)
    per_step = np.zeros(steps, dtype=np.float64) if record_timings else None
    state = variability.copy()
    last_value = np.zeros(n_nodes, dtype=np.float64)
    last_step = np.full(n_nodes, -1, dtype=np.int64)
    has_last = np.zeros(n_nodes, dtype=bool)
    age = np.full(n_nodes, 1000.0, dtype=np.float64)
    forced_steps = 0

    for t in range(steps):
        t_step = time.perf_counter() if record_timings else 0.0
        if forced is not None and forced[t].any():
            masks[t] = forced[t]
            forced_steps += 1
        else:
            weights = state * (1.0 - gamma ** np.minimum(age, 1000.0)) if mode == "staleness" else state
            if weights.sum() <= 0:
                weights = np.ones(n_nodes)
            chosen = _greedy_pick(
                base.copy(), base_diag.copy(), weights, k, observation_weight=observation_weight
            )
            masks[t, chosen] = True

        # 状态更新只使用当前已发生的观测；强制步与动态步一致。
        m = masks[t] & valid[t]
        if m.any():
            last_value[m] = values[t, m]
            last_step[m] = t
            has_last |= m
        age = np.where(m, 0.0, age + 1.0)
        if record_timings:
            per_step[t] = time.perf_counter() - t_step

    meta = {
        "k": int(k),
        "mode": mode,
        "gamma": gamma,
        "forced_steps": int(forced_steps),
        "equivalent_to": "greedy_online" if forced is None else "greedy_online_with_forced_rows",
    }
    if record_timings:
        meta["per_step_seconds"] = per_step.tolist()
    name = f"greedy_{mode}" if forced is None else f"greedy_{mode}_scheduled"
    return SelectionResult(name=name, masks=masks, meta=meta)
