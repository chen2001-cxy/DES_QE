"""Evaluate one frozen experiment-2 PQC V1 run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, per_context_regret  # noqa: E402
from qe.quantum.reporting import (  # noqa: E402
    paired_day_block_bootstrap,
    per_k_metrics,
    ranking_metrics,
    top1_rate,
)
from qe.quantum.train import build_model, evaluate_predictions, predict_ridge, predict_scores  # noqa: E402


def atomic_savez(path: Path, **arrays) -> str:
    """Write NPZ atomically; keep the temporary suffix .npz so NumPy cannot append another."""
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return qe_io.sha256_file(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--manifest", default="reports/experiment2/selection_manifest.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["cache"]
    index_path = ROOT / cfg["index"]["path"]
    manifest_path = ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = {run["run_id"]: (model, seed, run)
                for model, info in manifest["selected"].items()
                for seed, run in info["runs"].items()}
    if args.run_id not in selected:
        raise SystemExit(f"run not in frozen selection manifest: {args.run_id}")
    model_id, seed_key, entry = selected[args.run_id]
    run_dir = ROOT / "runs/experiment2" / args.run_id
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    if meta["run_id"] != args.run_id or meta["checkpoint_sha256"] != entry["checkpoint_sha256"]:
        raise SystemExit("manifest/run identity mismatch")
    expected_seed = None if model_id == "M5" else int(seed_key)
    if meta["seed"] != expected_seed:
        raise SystemExit("manifest seed mismatch")

    checks = {
        "config_sha256": qe_io.sha256_file_normalized(cfg_path),
        "cache_sha256": qe_io.sha256_file(cache_path),
        "index_sha256": qe_io.sha256_file(index_path),
        "checkpoint_sha256": qe_io.sha256_file(run_dir / "checkpoint.pt"),
        "selection_manifest_sha256": qe_io.sha256_file(manifest_path),
    }
    for key, actual in checks.items():
        if key == "selection_manifest_sha256":
            continue
        if actual.lower() != meta[key].lower():
            raise SystemExit(f"{key} mismatch: {actual} != {meta[key]}")

    data = load_experiment_data(cache_path, cfg["holdout"]["seed"], cfg["holdout"]["fraction"])
    model_id = meta["model"]
    eval_idx = np.flatnonzero(data.split.eval)

    if model_id == "M5":
        payload = torch.load(run_dir / "checkpoint.pt", weights_only=False)
        pred_scaled = predict_ridge(payload["model"], data, eval_idx)
    else:
        model = build_model(model_id, hidden=meta["hidden"], init_scale=meta["init_scale"])
        model.load_state_dict(torch.load(run_dir / "checkpoint.pt", weights_only=True))
        pred_scaled = predict_scores(model_id, model, data, eval_idx, np.arange(176))

    metrics = evaluate_predictions(data, pred_scaled, eval_idx, scaled=True)
    pred_raw = pred_scaled * data.label_scale
    labels = data.labels[eval_idx]
    metrics.update({
        "per_k": per_k_metrics(pred_raw, labels, data.domains),
        "ranking": ranking_metrics(pred_raw, labels, data.domains),
        "top1": top1_rate(pred_raw, labels, data.domains),
        "run_id": meta["run_id"],
        "model": model_id,
        "seed": meta["seed"],
        "selection_manifest_sha256": checks["selection_manifest_sha256"],
        "config_sha256": checks["config_sha256"],
        "cache_sha256": checks["cache_sha256"],
        "index_sha256": checks["index_sha256"],
        "checkpoint_sha256": checks["checkpoint_sha256"],
        "label_scale": float(data.label_scale),
    })
    days = np.rint(data.ctx[eval_idx, 0] * 11).astype(int)
    row = np.arange(len(eval_idx))
    regrets = {k: per_context_regret(pred_raw, labels, data.domains[k]["full"]) for k in (1, 2, 3)}
    regrets_seen = {k: per_context_regret(pred_raw, labels, data.domains[k]["seen"]) for k in (1, 2, 3)}
    regrets_unseen = {k: per_context_regret(pred_raw, labels, data.domains[k]["unseen"]) for k in (1, 2, 3)}
    metrics["days"] = sorted(set(days.tolist()))
    metrics["daily"] = {}
    for d in metrics["days"]:
        mask = days == d
        metrics["daily"][str(int(d))] = {
            "mae": float(np.mean(np.abs(pred_raw[mask] - labels[mask]))),
            "regret_full": {str(k): float(np.mean(regrets[k][mask])) for k in (1, 2, 3)},
            "regret_seen": {str(k): float(np.mean(regrets_seen[k][mask])) for k in (1, 2, 3)},
            "regret_unseen": {str(k): float(np.mean(regrets_unseen[k][mask])) for k in (1, 2, 3)},
        }
    metrics["bootstrap"] = None
    report_dir = ROOT / cfg["outputs"]["report_dir"] / meta["run_id"]
    if (report_dir / "metrics.json").exists():
        raise SystemExit(f"evaluation already exists, refusing overwrite: {report_dir}")
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_tmp = report_dir / "metrics.json.tmp"
    metrics["predictions_sha256"] = atomic_savez(
        report_dir / "predictions.npz", pred_raw=pred_raw, contexts=eval_idx, days=days,
        **{f"regret_k{k}": v for k, v in regrets.items()})
    metrics_tmp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(metrics_tmp, report_dir / "metrics.json")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
