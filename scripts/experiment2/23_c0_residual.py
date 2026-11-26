"""C0 protocol dry-run: raw V1 features, fold preprocessing, residual interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe import io as qe_io  # noqa: E402
from qe.quantum.features import (  # noqa: E402
    build_quantum_features, fit_standardizer, load_cache,
    split_cache, unseen_combination_index,
)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def array_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def context_days(cache: dict) -> np.ndarray:
    return np.rint(cache["ctx"][:, 0]).astype(int)


def seen_nonempty(cache: dict, holdout_seed: int = 2026) -> np.ndarray:
    sizes = cache["masks"][0].sum(axis=1).astype(int)
    holdout = unseen_combination_index(cache["masks"], seed=holdout_seed, fraction=0.2)
    return (~holdout) & (sizes > 0)


def fold_indices(cache: dict, fold: dict) -> tuple[np.ndarray, np.ndarray]:
    days = context_days(cache)
    split = split_cache(cache["ctx"])
    fit = np.flatnonzero(np.isin(days, fold["fit_days"]) & split.train)
    pred = np.flatnonzero(np.isin(days, fold["predict_days"]) & split.train)
    if not len(fit) or not len(pred):
        raise ValueError(f"empty fold: {fold['id']}")
    return fit, pred


def fit_fold_scaler(features: np.ndarray, fit_ctx: np.ndarray, domain: np.ndarray):
    """Fit only on fit-day contexts and seen/nonempty candidates."""
    return fit_standardizer(features[fit_ctx], keep_subsets=domain)


def residual_targets(labels: np.ndarray, base: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Raw-scale residual; unseen and empty-set entries are exactly zero."""
    out = np.asarray(labels, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    out[:, ~domain] = 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/c0_residual.yaml")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.dry_run:
        raise SystemExit("C0 training is not enabled in this protocol round")
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["inputs"]["cache"]["path"]
    graph = ROOT / cfg["inputs"]["graph"]["path"]
    if sha(cache_path) != cfg["inputs"]["cache"]["sha256"]:
        raise SystemExit("cache sha mismatch")
    if sha(graph) != cfg["inputs"]["graph"]["sha256"]:
        raise SystemExit("graph sha mismatch")
    man_path = ROOT / cfg["inputs"]["m6_source_manifest"]["path"]
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if sha(man_path) != cfg["inputs"]["m6_source_manifest"]["sha256"]:
        raise SystemExit("M6 source manifest sha mismatch")
    if man["selected"]["M6"]["candidate_hash"] != cfg["inputs"]["m6_source_manifest"]["candidate_hash"]:
        raise SystemExit("M6 candidate mismatch")
    for key, path in cfg["inputs"]["m6_source_manifest"]["checkpoints"].items():
        ck = ROOT / path
        seed = key[-1]
        if sha(ck) != man["selected"]["M6"]["runs"][seed]["checkpoint_sha256"]:
            raise SystemExit(f"M6 checkpoint mismatch: {key}")
    cache = load_cache(cache_path)
    features = build_quantum_features(cache["z"], cache["masks"])
    domain = seen_nonempty(cache)
    split = split_cache(cache["ctx"])
    train = np.flatnonzero(split.train)
    val = np.flatnonzero(split.val)
    eval_ctx = np.flatnonzero(split.eval)
    folds = []
    predict_days = []
    for f in cfg["folds"]:
        fit_ctx, pred_ctx = fold_indices(cache, f)
        scaler = fit_fold_scaler(features, fit_ctx, domain)
        pred_x = scaler.transform(features[pred_ctx])
        folds.append({
            "id": f["id"], "fit_contexts": int(len(fit_ctx)),
            "predict_contexts": int(len(pred_ctx)),
            "predict_days": sorted(set(context_days(cache)[pred_ctx].tolist())),
            "scaler_mean_sha256": array_sha(scaler.mean),
            "scaler_std_sha256": array_sha(scaler.std),
            "predict_feature_sha256": array_sha(pred_x),
        })
        predict_days.extend(f["predict_days"])
    if sorted(predict_days) != list(range(6)):
        raise SystemExit("fold predict days do not cover 0-5 exactly once")
    val_scaler = fit_standardizer(features[train], keep_subsets=domain)
    val_x = val_scaler.transform(features[val])
    out = {
        "status": "c0_protocol_dry_run_no_training",
        "cache_sha256": sha(cache_path), "graph_sha256": sha(graph),
        "m6_manifest_sha256": sha(man_path),
        "m6_candidate_hash": man["selected"]["M6"]["candidate_hash"],
        "m6_checkpoints_verified": 3,
        "split_counts": {"train": int(len(train)), "validation": int(len(val)),
                         "evaluation": int(len(eval_ctx))},
        "seen_nonempty_candidates": int(domain.sum()),
        "folds": folds,
        "validation_feature_sha256": array_sha(val_x),
        "raw_feature_sha256": array_sha(features[np.concatenate([train, val])]),
        "feature_shape": list(features[np.concatenate([train, val])].shape),
        "feature_names": ["last_value_mean", "age_mean", "variability_mean",
                          "degree_mean", "k_over_3", "time_sin"],
        "evaluation_labels_used": False,
        "evaluation_predictions_used": False,
        "quantum_residual_training": "blocked_until_c0_approved",
        "config_normalized_sha256": qe_io.sha256_file_normalized(ROOT / args.config),
    }
    outdir = ROOT / cfg["outputs"]["dry_run_dir"]
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / "dry_run.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
