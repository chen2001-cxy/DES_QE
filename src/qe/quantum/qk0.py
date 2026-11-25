"""Sampling and index helpers for QK-0."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def stratified_samples(contexts: np.ndarray, seen: np.ndarray, sizes: np.ndarray,
                       pool: np.ndarray, n: int, rng: np.random.Generator,
                       orders: tuple[int, ...] = (1, 2, 3)) -> tuple[np.ndarray, np.ndarray]:
    buckets = defaultdict(list)
    for ctx in contexts:
        for sub in np.flatnonzero(seen):
            if int(sizes[sub]) in orders:
                buckets[(int(pool[ctx]), int(sizes[sub]))].append((int(ctx), int(sub)))
    for key in buckets:
        rng.shuffle(buckets[key])
    keys = sorted(buckets)
    selected = []
    while len(selected) < n and any(buckets[k] for k in keys):
        for key in keys:
            if buckets[key] and len(selected) < n:
                selected.append(buckets[key].pop())
    if len(selected) < n:
        raise ValueError(f"not enough samples: {len(selected)} < {n}")
    arr = np.asarray(selected, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_index(data, cache, seed: int = 2026, orders: tuple[int, ...] = (1, 2, 3)) -> dict:
    rng = np.random.default_rng(seed)
    sizes = data.subset_sizes
    pool = cache["ctx"][:, 4].astype(int)
    train_ctx, train_sub = stratified_samples(
        np.flatnonzero(data.split.train), data.seen, sizes, pool, 512, rng, orders
    )
    val_ctx, val_sub = stratified_samples(
        np.flatnonzero(data.split.val), data.seen, sizes, pool, 256, rng, orders
    )
    train_pairs = np.stack([train_ctx, train_sub], axis=1)
    landmark_idx = rng.choice(len(train_pairs), size=128, replace=False)
    landmark_idx.sort()

    val_contexts = []
    val_days = sorted(set(cache["ctx"][np.flatnonzero(data.split.val), 0].astype(int).tolist()))
    for day in val_days:
        for p in (0, 1, 2):
            candidates = [int(c) for c in np.flatnonzero(data.split.val)
                          if int(cache["ctx"][c, 0]) == day and int(cache["ctx"][c, 4]) == p]
            if not candidates:
                raise ValueError(f"no validation context for day={day} pool={p}")
            val_contexts.append(int(rng.choice(candidates)))
    if len(val_contexts) != 9:
        raise ValueError(f"expected 9 validation contexts, got {len(val_contexts)}")
    return {
        "train_contexts": train_ctx,
        "train_subsets": train_sub,
        "validation_contexts": np.asarray(val_contexts, dtype=np.int64),
        "validation_samples_contexts": val_ctx,
        "validation_samples_subsets": val_sub,
        "landmarks": landmark_idx,
        "seed": np.array(seed),
        "evaluation_contexts": np.array([], dtype=np.int64),
        "orders": np.asarray(orders, dtype=np.int64),
    }


def save_index(path, index: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **index)


def load_index(path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}

def select_lambda(rows: list[dict], lambdas: list[float]) -> dict:
    """Select lambda by validation regret, then validation MAE, then lambda order."""
    order = {float(v): i for i, v in enumerate(lambdas)}
    return min(rows, key=lambda r: (
        float(r["validation_regret"]), float(r["validation_sample_mae"]), order[float(r["lambda"])]
    ))


def kernel_diagnostics(K_nm: np.ndarray, K_mm: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> dict:
    """Diagnostics for the Nyström feature map; all labels are used for KTA."""
    K_mm = (np.asarray(K_mm, dtype=np.float64) + np.asarray(K_mm, dtype=np.float64).T) / 2.0
    K_nm = np.asarray(K_nm, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    off = K_mm[~np.eye(len(K_mm), dtype=bool)]
    vals, vecs = np.linalg.eigh(K_mm + eps * np.eye(len(K_mm)))
    vals = np.maximum(vals, eps)
    inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    Phi = K_nm @ inv_sqrt
    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    y_c = y - y.mean()
    kta_num = float(np.linalg.norm(Phi_c.T @ y_c) ** 2)
    kta_den = float(np.linalg.norm(Phi_c, "fro") ** 2 * np.linalg.norm(y_c) ** 2)
    centered = K_mm - K_mm.mean(axis=0, keepdims=True) - K_mm.mean(axis=1, keepdims=True) + K_mm.mean()
    ceig = np.maximum(np.linalg.eigvalsh((centered + centered.T) / 2.0), 0.0)
    total = ceig.sum()
    if total <= 0:
        effective_rank = 0
    else:
        effective_rank = int(np.searchsorted(np.cumsum(ceig) / total, 0.95) + 1)
    return {
        "mm_offdiag_mean": float(off.mean()),
        "mm_offdiag_std": float(off.std()),
        "mm_diag_mean": float(np.diag(K_mm).mean()),
        "mm_min_eig": float(np.linalg.eigvalsh(K_mm).min()),
        "mm_condition_number_jitter": float(np.linalg.cond(K_mm + eps * np.eye(len(K_mm)))),
        "effective_rank_95": effective_rank,
        "centered_kta": float(kta_num / kta_den) if kta_den > 0 else 0.0,
        "n_train": int(len(K_nm)),
        "n_landmarks": int(len(K_mm)),
    }
