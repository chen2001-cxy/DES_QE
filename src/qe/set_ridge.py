"""方案 C 的二阶对照：相对空集的差分特征 + 只缩放的岭回归。

空集的特征向量全为 0，因此线性模型对空集的预测严格为 0。
"""

from __future__ import annotations

import numpy as np


def set_features(z: np.ndarray, masks: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    """每个集合一行：sum z_i、sum_{i<j}(z_i+z_j)、sum_{i<j}|z_i-z_j|、ctx，再做空集差分。"""
    n_sets, n_nodes, f = masks.shape[0], masks.shape[1], z.shape[1]
    out = np.zeros((n_sets, 3 * f + ctx.size), dtype=np.float64)
    zi = z[None, :, :] * masks[:, :, None]
    out[:, :f] = zi.sum(axis=1)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            pair = masks[:, i] & masks[:, j]
            if not pair.any():
                continue
            out[pair, f:2 * f] += z[i] + z[j]
            out[pair, 2 * f:3 * f] += np.abs(z[i] - z[j])
    out[:, 3 * f:] = ctx
    return out - out[0:1]


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> dict:
    """只按列尺度缩放（不减均值），拟合无截距线性模型。"""
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0
    Xs = X / scale
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ y)
    return {"w": w, "scale": scale, "alpha": float(alpha)}


def predict(X: np.ndarray, model: dict) -> np.ndarray:
    return (X / model["scale"]) @ model["w"]
