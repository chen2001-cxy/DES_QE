"""Evaluation metrics and paired day-block intervals for experiment 2."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def subset_prediction_metrics(pred: np.ndarray, labels: np.ndarray, idx: np.ndarray) -> dict:
    p = pred[:, idx]
    y = labels[:, idx]
    return {"mae": float(np.mean(np.abs(p - y))), "rmse": float(np.sqrt(np.mean((p - y) ** 2)))}


def per_k_metrics(pred: np.ndarray, labels: np.ndarray, domains: dict) -> dict:
    return {
        f"k{k}": {
            "full": subset_prediction_metrics(pred, labels, domains[k]["full"]),
            "seen": subset_prediction_metrics(pred, labels, domains[k]["seen"]),
            "unseen": subset_prediction_metrics(pred, labels, domains[k]["unseen"]),
        }
        for k in (1, 2, 3)
    }


def ranking_metrics(pred: np.ndarray, labels: np.ndarray, domains: dict) -> dict:
    out = {}
    for k in (1, 2, 3):
        idx = domains[k]["full"]
        p = pred[:, idx]
        y = labels[:, idx]
        vals = {"spearman": [], "kendall": []}
        for row in range(len(p)):
            if np.allclose(p[row], p[row, :1]):
                continue
            vals["spearman"].append(float(spearmanr(p[row], y[row]).statistic))
            vals["kendall"].append(float(kendalltau(p[row], y[row]).statistic))
        out[f"k{k}"] = {
            name: (float(np.nanmean(v)) if len(v) else None) for name, v in vals.items()
        }
    return out


def top1_rate(pred: np.ndarray, labels: np.ndarray, domains: dict) -> dict:
    out = {}
    for k in (1, 2, 3):
        idx = domains[k]["full"]
        picked = idx[np.argmax(pred[:, idx], axis=1)]
        best = idx[np.argmax(labels[:, idx], axis=1)]
        out[f"k{k}"] = float(np.mean(picked == best))
    return out


def paired_day_block_bootstrap(diff: np.ndarray, days: np.ndarray, reps: int = 10000, seed: int = 2026) -> dict:
    """diff is per-context PQC minus reference; day blocks are resampled whole."""
    unique = np.unique(days)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(reps):
        pick = rng.integers(0, len(unique), size=len(unique))
        vals = np.concatenate([diff[days == unique[i]] for i in pick])
        means.append(float(np.mean(vals)))
    means = np.asarray(means)
    return {"mean": float(np.mean(diff)), "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975)), "reps": reps, "days": int(len(unique))}
