"""统一冻结重建器：图拉普拉斯正则化 + 时间先验。

模型（逐时刻 t，标准化空间）：

    min_x  Σ_{i∈S_t} (x_i - y_i)^2
         + β Σ_{i∉S_t} (x_i - h_{i,t})^2
         + α x^T L x

- ``S_t`` 当前被观测的节点，``y`` 是它们的读数；
- ``h`` 是由**历史或训练集**得到的时间先验；
- ``L`` 是数据层的对称归一化拉普拉斯；
- ``α`` 空间平滑强度，``β`` 对先验的信任程度。

闭式解：

    (αL + diag(β + (1-β)·m)) x = (1-m)·β·h + m·y

时间先验共五种（哪种被采用由验证集网格决定，不预先指定）：

1. ``last_observed``：上一次观测值，未观测过的节点停在初值；
2. ``ewma``：观测值的指数滑动平均；
3. ``persistence``：上一时刻的重建结果；
4. ``climatology``：训练集同"工作日/周末 × 小时"的历史均值；
5. ``blend``：``γ^age·last_observed + (1-γ^age)·climatology``，
   ``age`` 是该节点距上次被观测的步数——既保留新鲜读数，又不会让长期未选中的
   节点停在过期值上（这是静态布设与动态选择最本质的差别之一）。

``reconstruct`` 只读取 ``m == 1`` 位置上的真值，因此可直接用于在线评价。

阅读提示
--------
- 全项目只有一个重建器：解 (αL + diag(β+(1-β)m)) x = (1-m)βh + m·y。
  m 是"被选中"的 0/1 向量，所以方程只读取被选位置的真值，可直接在线用。
- α 控制空间平滑（0 表示不用图），β 控制未观测点向先验收缩的强度。
- `trajectory` 里 `blend` 先验 = γ^age · 上次观测 + (1-γ^age) · 气候态；
  只有被选且有效的节点会更新 last/age —— 这是因果性的关键，别改成用 values 更新。
- `prior_covariance` 返回无观测时的先验协方差，供 A-最优贪心打分。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from collections import OrderedDict

from scipy.linalg import cho_factor, cho_solve

PRIOR_MODES = ("last_observed", "ewma", "persistence", "climatology", "blend")
CLIMATOLOGY_BINS = 2 * 24  # 工作日/周末 × 24 小时


def _day_of_week(index) -> np.ndarray:
    """兼容 pandas 3.1 的改名（dayofweek → day_of_week）。"""
    if hasattr(index, "day_of_week"):
        return np.asarray(index.day_of_week)
    return np.asarray(index.dayofweek)


@dataclass(frozen=True)
class ReconConfig:
    """一组冻结的模型参数。"""

    alpha: float
    beta: float
    prior: str = "climatology"
    ewma_rho: float = 0.9
    blend_gamma: float = 0.9

    def __post_init__(self) -> None:
        if self.prior not in PRIOR_MODES:
            raise ValueError(f"未知先验 {self.prior!r}，可选 {PRIOR_MODES}")
        if self.alpha < 0 or not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"参数越界：alpha={self.alpha}, beta={self.beta}")

    def as_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "prior": self.prior,
            "ewma_rho": self.ewma_rho,
            "blend_gamma": self.blend_gamma,
        }

    @property
    def needs_climatology(self) -> bool:
        return self.prior in ("climatology", "blend")


@dataclass
class ReconResult:
    """一次轨迹重建的结果。"""

    estimates: np.ndarray  # (T, N) 标准化空间
    steps_without_observation: int = 0


# ----------------------------------------------------------------- 气候态
def build_climatology(
    values: np.ndarray,
    valid: np.ndarray,
    timestamps,
    steps: np.ndarray,
    min_samples: int = 10,
) -> np.ndarray:
    """用训练段构造 (节点, 工作日/周末, 小时) 均值表，形状 (N, 2, 24)。

    每个格子不足 ``min_samples`` 个有效样本时，退化为该节点的训练段全局均值。
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    n_nodes = values.shape[1]
    hours = np.asarray(timestamps.hour)
    weekend = (_day_of_week(timestamps) >= 5).astype(int)

    block = values[steps]
    block_valid = valid[steps]
    node_mean = np.divide(
        np.where(block_valid, block, 0.0).sum(axis=0),
        np.maximum(block_valid.sum(axis=0), 1),
    )

    table = np.empty((n_nodes, 2, 24), dtype=np.float64)
    for w in range(2):
        for h in range(24):
            mask = (weekend[steps] == w) & (hours[steps] == h)
            if not mask.any():
                table[:, w, h] = node_mean
                continue
            sub_values = block[mask]
            sub_valid = block_valid[mask]
            counts = sub_valid.sum(axis=0)
            sums = np.where(sub_valid, sub_values, 0.0).sum(axis=0)
            mean = np.divide(sums, np.maximum(counts, 1))
            table[:, w, h] = np.where(counts >= min_samples, mean, node_mean)
    return table


def climatology_series(table: np.ndarray, timestamps) -> np.ndarray:
    """把 (N,2,24) 表展开成与时间轴对齐的 (T,N) 先验序列。"""
    hours = np.asarray(timestamps.hour)
    weekend = (_day_of_week(timestamps) >= 5).astype(int)
    return np.asarray(table)[:, weekend, hours].T  # (T, N)


# ----------------------------------------------------------------- 重建器
class LaplacianReconstructor:
    """固定拓扑上的线性重建器。"""

    def __init__(self, laplacian: np.ndarray, config: ReconConfig):
        laplacian = np.asarray(laplacian, dtype=np.float64)
        if laplacian.shape[0] != laplacian.shape[1]:
            raise ValueError(f"拉普拉斯必须是方阵，收到 {laplacian.shape}")
        self.laplacian = laplacian
        self.config = config
        self._alpha_l = config.alpha * laplacian
        self.n_nodes = laplacian.shape[0]
        # 掩码 → Cholesky 分解缓存（LRU，容量 32）；固定集合下最多 8 种有效掩码
        self._factor_cache: OrderedDict[bytes, object] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def _solve(self, observed: np.ndarray, y: np.ndarray, prior: np.ndarray) -> np.ndarray:
        # m=1 的位置：方程退化为 x_i = y_i（正好穿过观测点）
        # m=0 的位置：向先验 h 收缩，收缩强度由 β 与图平滑项共同决定
        m = observed.astype(np.float64)
        key = np.packbits(observed.astype(bool)).tobytes()
        factor = self._factor_cache.get(key)
        if factor is None:
            self.cache_misses += 1
            diagonal = self.config.beta + (1.0 - self.config.beta) * m
            matrix = self._alpha_l + np.diag(diagonal)
            factor = cho_factor(matrix, lower=True, check_finite=False)
            self._factor_cache[key] = factor
            self._factor_cache.move_to_end(key)
            if len(self._factor_cache) > 32:
                self._factor_cache.popitem(last=False)
        else:
            self.cache_hits += 1
            self._factor_cache.move_to_end(key)
        # 右端：(1-m)βh + m·y —— 只把被选位置的真实观测放进来
        rhs = (1.0 - m) * self.config.beta * prior + m * y
        return cho_solve(factor, rhs, check_finite=False)

    def trajectory(
        self,
        values: np.ndarray,
        valid: np.ndarray,
        observed: np.ndarray,
        climatology: np.ndarray | None = None,
        initial_last: np.ndarray | None = None,
        eval_steps: np.ndarray | None = None,
    ) -> ReconResult:
        """沿时间重建整条轨迹。

        values      : (T, N) 标准化后的真值（缺失处无意义）
        valid       : (T, N) 原始是否有可靠真值
        observed    : (T, N) 本轮是否被选中
        climatology : (T, N) 气候态先验，prior 为 climatology/blend 时必需
        initial_last: (N,)  区间开始前最后一次有效观测，用于 blend 的初值
        eval_steps  : 只在这些时刻求解（仍逐步更新历史状态）。
                      blend / climatology / last_observed 可直接跳步；
                      persistence 依赖上一步重建值，禁止跳步；
                      ewma 当前也限制跳步（它只用旧先验与当前观测，是否开放需单独测试）。
        """
        values = np.asarray(values, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        observed = np.asarray(observed, dtype=bool)
        if values.shape != valid.shape or values.shape != observed.shape:
            raise ValueError("values / valid / observed 形状必须一致")
        if self.config.needs_climatology:
            if climatology is None:
                raise ValueError(f"prior={self.config.prior} 需要 climatology 序列")
            climatology = np.asarray(climatology, dtype=np.float64)
            if climatology.shape != values.shape:
                raise ValueError("climatology 形状必须与 values 一致")

        steps, n_nodes = values.shape
        eval_mask = np.ones(steps, dtype=bool)
        if eval_steps is not None:
            if self.config.prior in ("persistence", "ewma"):
                raise ValueError("该先验依赖上一步估计值，不能只求解部分时刻")
            eval_mask[:] = False
            eval_mask[np.asarray(eval_steps, dtype=np.int64)] = True
        estimates = np.full((steps, n_nodes), np.nan, dtype=np.float64)
        prior = np.zeros(n_nodes, dtype=np.float64)
        if initial_last is not None:
            prior = np.asarray(initial_last, dtype=np.float64).copy()

        last = prior.copy()
        age = np.full(n_nodes, 1000.0, dtype=np.float64)
        no_obs = 0

        for t in range(steps):
            m = observed[t] & valid[t]
            if not m.any():
                no_obs += 1
            y = values[t]

            # h 只由历史（last/age/climatology）决定，不读 values[t]
            # 未评价时刻不构造先验（blend/climatology），状态更新仍逐步进行
            h = prior
            if eval_mask[t] or self.config.prior in ("persistence", "ewma", "last_observed"):
                if self.config.prior == "climatology":
                    h = climatology[t]
                elif self.config.prior == "blend":
                    decay = self.config.blend_gamma ** np.minimum(age, 1000.0)
                    h = decay * last + (1.0 - decay) * climatology[t]

            if eval_mask[t]:
                x = self._solve(m, y, h)
                estimates[t] = x
            else:
                x = None

            # 状态更新只使用当前已发生的观测；未选节点保持原状态、age+1。
            if self.config.prior == "persistence":
                prior = x if x is not None else prior
            elif self.config.prior == "last_observed":
                prior = np.where(m, y, prior)
            elif self.config.prior == "ewma":
                rho = self.config.ewma_rho
                prior = np.where(m, rho * prior + (1.0 - rho) * y, prior)
            else:  # climatology / blend：只更新"最近一次观测"与年龄
                last = np.where(m, y, last)
                age = np.where(m, 0.0, age + 1.0)

        return ReconResult(estimates=estimates, steps_without_observation=no_obs)

    def state_at(
        self,
        values: np.ndarray,
        valid: np.ndarray,
        observed: np.ndarray,
        climatology: np.ndarray | None = None,
        initial_last: np.ndarray | None = None,
        t: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """推进到 t（不含 t）时的历史状态：last、age 与 t 时刻的 blend 先验。

        只用于"共享历史、在 t 分叉"的分析：历史观测由调用方给定，
        不读取 t 时刻的未选真值。
        """
        steps, n_nodes = values.shape
        last = np.zeros(n_nodes) if initial_last is None else np.asarray(initial_last, dtype=np.float64).copy()
        age = np.full(n_nodes, 1000.0)
        for step in range(t):
            m = observed[step] & valid[step]
            if m.any():
                last[m] = values[step][m]
                age[m] = 0.0
            age[~m] += 1.0
        if self.config.prior == "climatology":
            h = climatology[t]
        elif self.config.prior == "blend":
            decay = self.config.blend_gamma ** np.minimum(age, 1000.0)
            h = decay * last + (1.0 - decay) * climatology[t]
        else:
            h = last
        return last, age, h

    def prior_covariance(self) -> np.ndarray:
        """无任何观测时的先验协方差 (αL + βI)^{-1}，供 A-最优贪心使用。"""
        matrix = self._alpha_l + self.config.beta * np.eye(self.n_nodes)
        return np.linalg.inv(matrix)
