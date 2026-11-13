"""集合效用的组合分解工具（方案 A / B 共用）。

约定：U(S) 是"相对共同参考的误差下降"，越大越好；空集 U(∅)=0 时退化为原始效用。
交互项用 Möbius 反演（有限差分），与 05 的三阶纯交互定义一致。

- 一阶（单点）: I1({i}) = U({i}) - U(∅)
- 二阶         : I2({i,j}) = U({i,j}) - U({i}) - U({j}) + U(∅)
- 三阶         : I3({i,j,k}) = U(S) - Σ_pair U + Σ_single U - U(∅)
"""

from __future__ import annotations

import itertools
from typing import Callable, Iterable


def mobius(utility: Callable[[tuple[int, ...]], float], subset: tuple[int, ...]) -> float:
    """单个集合的 Möbius 系数（纯交互项）。"""
    total = 0.0
    for r in range(len(subset) + 1):
        for chosen in itertools.combinations(subset, r):
            total += (-1) ** (len(subset) - len(chosen)) * utility(tuple(sorted(chosen)))
    return total


def marginal(utility: Callable[[tuple[int, ...]], float], context: Iterable[int], node: int) -> float:
    """节点 node 加入上下文 context 后的边际效用。"""
    base = tuple(sorted(context))
    if node in base:
        raise ValueError("node 已在上下文集合中")
    return utility(tuple(sorted(base + (node,)))) - utility(base)


def decomposition_table(utility: Callable[[tuple[int, ...]], float], nodes: list[int]) -> dict:
    """枚举 ≤3 阶，返回一阶/二阶/三阶交互表。"""
    singles = {(i,): mobius(utility, (i,)) for i in nodes}
    pairs = {}
    for i, j in itertools.combinations(nodes, 2):
        pairs[(i, j)] = mobius(utility, (i, j))
    triples = {}
    for i, j, k in itertools.combinations(nodes, 3):
        triples[(i, j, k)] = mobius(utility, (i, j, k))
    return {"singles": singles, "pairs": pairs, "triples": triples}


def day_block_bootstrap(values, days, reps: int, seed: int) -> list[float]:
    """按自然日重采样，返回每次重采样的均值。"""
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    days = np.asarray(days)
    unique, inverse = np.unique(days, return_inverse=True)
    # 每日充分统计量：和与样本数；重采样时按权重合并，避免拼接整日数组
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(unique), size=len(unique))
        w = np.bincount(pick, minlength=len(unique)).astype(np.float64)
        total = float((w * sums).sum())
        n = float((w * counts).sum())
        out.append(total / max(n, 1.0))
    return out
