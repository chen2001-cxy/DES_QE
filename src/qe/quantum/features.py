"""Quantum V1 feature and split interface for METR-LA set-utility cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qe.sets_scaling import fit_label_scale

FEATURE_NAMES = (
    "last_value_mean",
    "age_mean",
    "variability_mean",
    "degree_mean",
    "k_over_3",
    "time_sin",
)
_NODE_FEATURE_INDEX = (0, 1, 6, 7)  # last_value, age, variability, degree
_TIME_SIN_INDEX = 10


@dataclass(frozen=True)
class CacheSplit:
    train: np.ndarray
    val: np.ndarray
    eval: np.ndarray


def load_cache(path: str | Path) -> dict:
    data = np.load(Path(path), allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.float64),
        "losses": data["losses"].astype(np.float64),
        "masks": data["masks"].astype(bool),
        "z": data["z"].astype(np.float64),
        "ctx": data["ctx"].astype(np.float64),
        "subsets": data["subsets"],
        "identity": str(data["identity"]),
        "timestamps": data["timestamps"],
        "features": data["features"],
    }


def build_quantum_features(z: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Build (N, 176, 6) summaries from node features and set masks.

    Empty sets have zero means and k/3=0; time_sin is kept for the context.
    """
    if z.ndim != 3 or masks.ndim != 3:
        raise ValueError("z and masks must be 3-D")
    n_contexts, n_sets, n_nodes = masks.shape
    if z.shape[:2] != (n_contexts, n_nodes):
        raise ValueError("z/masks context/node dimensions do not match")

    counts = masks.sum(axis=2)
    out = np.zeros((n_contexts, n_sets, len(FEATURE_NAMES)), dtype=np.float64)
    for out_col, node_col in enumerate(_NODE_FEATURE_INDEX):
        out[:, :, out_col] = (
            z[:, None, :, node_col] * masks
        ).sum(axis=2) / np.maximum(counts, 1)
    out[:, :, 4] = counts / 3.0
    out[:, :, 5] = z[:, 0, _TIME_SIN_INDEX][:, None]
    return out


def split_cache(ctx: np.ndarray, train_days: int = 6, val_days: int = 3) -> CacheSplit:
    days = ctx[:, 0].astype(int)
    train = days < train_days
    val = (days >= train_days) & (days < train_days + val_days)
    evaluation = days >= train_days + val_days
    return CacheSplit(train=train, val=val, eval=evaluation)


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            return (x - self.mean.reshape(1, -1)) / self.std.reshape(1, -1)
        return (x - self.mean) / self.std


def fit_standardizer(x_train: np.ndarray, keep_subsets: np.ndarray | None = None) -> Standardizer:
    if keep_subsets is not None:
        x_train = x_train[:, keep_subsets.astype(bool), :]
    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return Standardizer(mean=mean, std=std)


def angle_map(x_standardized: np.ndarray) -> np.ndarray:
    """Map standardized inputs to conservative [-pi/2, pi/2] angles."""
    return (np.pi / 2.0) * np.tanh(x_standardized)


def fit_label_scale_train(labels_train: np.ndarray, keep_subsets: np.ndarray | None = None) -> float:
    if keep_subsets is not None:
        labels_train = labels_train[:, keep_subsets.astype(bool)]
    return fit_label_scale(labels_train)


def unseen_combination_index(
    masks: np.ndarray,
    seed: int = 2026,
    fraction: float = 0.2,
) -> np.ndarray:
    """Return a boolean holdout mask over the 176 structural subsets.

    The empty set is always kept in training; held-out subsets are stratified
    by k=1/2/3. The same structural index is used across pools/contexts.
    """
    sizes = masks[0].sum(axis=1).astype(int)
    holdout = np.zeros(len(sizes), dtype=bool)
    rng = np.random.default_rng(seed)
    for k in (1, 2, 3):
        idx = np.flatnonzero(sizes == k)
        n_hold = max(1, int(round(len(idx) * fraction)))
        holdout[rng.choice(idx, size=n_hold, replace=False)] = True
    holdout[0] = False
    return holdout
