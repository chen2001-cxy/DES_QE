"""重采样与多重比较的公共实现。

这里只放"可被手算验证"的小函数，避免统计逻辑散落在脚本里无法单独测试。

阅读提示
--------
- `resample_day_blocks` 接收**日期索引**，按索引取出每日分子/分母后再求和；
  不能用 `indices @ daily_values`——那是把"日期编号"当成了"该日期被抽中的次数"。
- `indices_to_counts` 提供等价的频数矩阵写法，仅用于交叉验证。
"""

from __future__ import annotations

import numpy as np


def resample_day_blocks(num: np.ndarray, den: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """按日期索引重采样日块，返回每次重采样的 Σnum / Σden。

    参数
    ----
    num, den : 每个自然日的误差分子与分母，形状 (n_days,)
    indices  : 重采样索引，形状 (B, n_days)，元素为 0..n_days-1 的日期编号

    示例：num=[10,20,100]，indices=[0,0,2] → (10+10+100)/3 = 40，
    而旧写法 `indices @ num` 会得到 0*10+0*20+2*100 = 200（错误）。
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)
    drawn_num = np.take(num, indices).sum(axis=1)
    drawn_den = np.take(den, indices).sum(axis=1)
    return drawn_num / drawn_den


def indices_to_counts(indices: np.ndarray, n_days: int) -> np.ndarray:
    """把日期索引转成频数矩阵，形状 (B, n_days)，用于交叉验证。"""
    indices = np.asarray(indices, dtype=np.int64)
    counts = np.zeros((indices.shape[0], n_days), dtype=np.float64)
    rows = np.repeat(np.arange(indices.shape[0]), indices.shape[1])
    np.add.at(counts, (rows, indices.ravel()), 1.0)
    return counts


def holm(p_values: list[float]) -> list[float]:
    """Holm 校正（输入未舍入的 p 值，返回同序调整后 p 值）。"""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()
