"""Experiment 2 data interface, metrics and training helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qe.quantum.features import (
    angle_map,
    build_quantum_features,
    fit_label_scale_train,
    fit_standardizer,
    load_cache,
    split_cache,
    unseen_combination_index,
)


@dataclass
class ExperimentData:
    labels: np.ndarray
    losses: np.ndarray
    masks: np.ndarray
    qfeatures: np.ndarray
    qempty: np.ndarray
    z: np.ndarray
    ctx: np.ndarray
    split: object
    holdout: np.ndarray
    seen: np.ndarray
    subset_sizes: np.ndarray
    domains: dict
    label_scale: float
    qscaler: object
    z_mean: np.ndarray
    z_std: np.ndarray


def context_vector(ctx: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Five fixed context scalars; epoch is never used."""
    day = ctx[:, 0] / 11.0
    slot = ctx[:, 1] / 287.0
    time_sin = z[:, 0, 10]
    time_cos = z[:, 0, 11]
    pool = ctx[:, 4] / 2.0
    return np.stack([day, slot, time_sin, time_cos, pool], axis=1)


def make_run_id(model_id: str, trial_hash: str, cache_hash: str, seed: int | None) -> str:
    suffix = f"_s{seed}" if seed is not None else ""
    return f"{model_id}_{trial_hash[:8]}_{cache_hash[:8]}{suffix}"


def load_experiment_data(cache_path: str | Path, holdout_seed: int = 2026, fraction: float = 0.2) -> ExperimentData:
    data = load_cache(cache_path)
    q = build_quantum_features(data["z"], data["masks"])
    split = split_cache(data["ctx"])
    holdout = unseen_combination_index(data["masks"], seed=holdout_seed, fraction=fraction)
    seen = ~holdout
    sizes = data["masks"][0].sum(axis=1).astype(int)
    domains = {}
    for k in (1, 2, 3):
        full = np.flatnonzero(sizes == k)
        domains[k] = {
            "full": full,
            "seen": full[seen[full]],
            "unseen": full[holdout[full]],
        }

    qscaler = fit_standardizer(q[split.train], keep_subsets=seen)
    q_std = qscaler.transform(q)
    qempty = q_std[:, 0, :].copy()

    z_train = data["z"][split.train]
    z_mean = z_train.mean(axis=(0, 1), keepdims=True)
    z_std = z_train.std(axis=(0, 1), keepdims=True)
    z_std = np.where(z_std < 1e-8, 1.0, z_std)
    z_scaled = (data["z"] - z_mean) / z_std

    label_scale = fit_label_scale_train(data["labels"][split.train], keep_subsets=seen)
    return ExperimentData(
        labels=data["labels"],
        losses=data["losses"],
        masks=data["masks"],
        qfeatures=q_std,
        qempty=qempty,
        z=z_scaled,
        ctx=context_vector(data["ctx"], data["z"]),
        split=split,
        holdout=holdout,
        seen=seen,
        subset_sizes=sizes,
        domains=domains,
        label_scale=label_scale,
        qscaler=qscaler,
        z_mean=z_mean,
        z_std=z_std,
    )


def per_context_regret(pred: np.ndarray, labels: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per-context regret; ties resolved by the fixed candidate index."""
    picked = idx[np.argmax(pred[:, idx], axis=1)]
    best = idx[np.argmax(labels[:, idx], axis=1)]
    rows = np.arange(len(picked))
    return labels[rows, best] - labels[rows, picked]


def regret_by_k(pred: np.ndarray, labels: np.ndarray, domains: dict, which: str = "full") -> dict:
    """Mean regret per k; ties resolved by the fixed candidate index."""
    out = {}
    for k in (1, 2, 3):
        idx = domains[k][which]
        if idx.size == 0:
            continue
        out[k] = float(np.mean(per_context_regret(pred, labels, idx)))
    return out


def mean_regret(pred: np.ndarray, labels: np.ndarray, domains: dict, which: str = "seen") -> float:
    r = regret_by_k(pred, labels, domains, which)
    return float(np.mean(list(r.values())))


def save_combination_index(path: Path, data: ExperimentData, cache_sha256: str, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        holdout=data.holdout,
        seen=data.seen,
        subset_sizes=data.subset_sizes,
        k1_full=data.domains[1]["full"],
        k2_full=data.domains[2]["full"],
        k3_full=data.domains[3]["full"],
        k1_seen=data.domains[1]["seen"],
        k2_seen=data.domains[2]["seen"],
        k3_seen=data.domains[3]["seen"],
        k1_unseen=data.domains[1]["unseen"],
        k2_unseen=data.domains[2]["unseen"],
        k3_unseen=data.domains[3]["unseen"],
        cache_sha256=np.array(cache_sha256),
        seed=np.array(seed),
    )
