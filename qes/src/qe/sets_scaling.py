"""标签缩放：只除以训练段尺度，不减均值，保证空集效用在还原后仍为 0。"""

from __future__ import annotations

import numpy as np


def fit_label_scale(y_train: np.ndarray) -> float:
    scale = float(np.std(y_train))
    return scale if scale > 0 else 1.0


def to_scaled(y: np.ndarray, scale: float) -> np.ndarray:
    return y / scale


def from_scaled(y_scaled: np.ndarray, scale: float) -> np.ndarray:
    return y_scaled * scale
