"""Stable candidate identities for experiment 2."""

from __future__ import annotations

import hashlib
import json


def hash_payload(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def candidate_payload(*, config_sha256: str, cache_sha256: str, index_sha256: str,
                      lr: float, init_scale: float, hidden: int, alpha: float,
                      epochs: int, batch_contexts: int) -> dict:
    """Model and seed are deliberately excluded."""
    return {
        "config_sha256": config_sha256, "cache_sha256": cache_sha256,
        "index_sha256": index_sha256, "lr": lr, "init_scale": init_scale,
        "hidden": hidden, "alpha": alpha, "epochs": epochs,
        "batch_contexts": batch_contexts,
    }


def candidate_hash(**kwargs) -> str:
    return hash_payload(candidate_payload(**kwargs))


def grid_candidates(cfg: dict, config_sha256: str, cache_sha256: str, index_sha256: str) -> list[dict]:
    """Return exactly 96 planned runs: 18 M1/M2/M3/M4/M6, 6 M5."""
    training = cfg["training"]
    base = {"config_sha256": config_sha256, "cache_sha256": cache_sha256,
            "index_sha256": index_sha256, "epochs": int(training["epochs"]),
            "batch_contexts": int(training["batch_contexts"])}
    rows = []
    for model_id in ("M1", "M2"):
        for lr in training["learning_rates"]:
            for init_scale in training["pqc_init_scales"]:
                h = {**base, "lr": float(lr), "init_scale": float(init_scale),
                     "hidden": 32, "alpha": 1.0}
                cand = candidate_hash(**h)
                for seed in training["seeds"]:
                    rows.append({"model": model_id, "candidate_hash": cand, "hyper": h, "seed": seed})
    for model_id in ("M3", "M4", "M6"):
        for lr in training["learning_rates"]:
            for hidden in training["hidden_dims"]:
                h = {**base, "lr": float(lr), "init_scale": 0.01,
                     "hidden": int(hidden), "alpha": 1.0}
                cand = candidate_hash(**h)
                for seed in training["seeds"]:
                    rows.append({"model": model_id, "candidate_hash": cand, "hyper": h, "seed": seed})
    for alpha in training["ridge_alphas"]:
        h = {**base, "lr": 0.0, "init_scale": 0.0, "hidden": 32, "alpha": float(alpha)}
        rows.append({"model": "M5", "candidate_hash": candidate_hash(**h), "hyper": h, "seed": None})
    return rows
