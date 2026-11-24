"""Evaluate one frozen experiment-2 PQC V1 run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data  # noqa: E402
from qe.quantum.train import build_model, evaluate_predictions, predict_ridge, predict_scores  # noqa: E402


def ranking_metrics(pred: np.ndarray, labels: np.ndarray, domains: dict) -> dict:
    out = {}
    for k in (1, 2, 3):
        idx = domains[k]["full"]
        p = pred[:, idx]
        y = labels[:, idx]
        if np.allclose(p, p[:, :1]):
            out[f"k{k}"] = {"spearman": None, "kendall": None}
            continue
        out[f"k{k}"] = {
            "spearman": float(spearmanr(p.ravel(), y.ravel()).statistic),
            "kendall": float(kendalltau(p.ravel(), y.ravel()).statistic),
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    data = load_experiment_data(ROOT / cfg["cache"], cfg["holdout"]["seed"], cfg["holdout"]["fraction"])
    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    model_id = meta["model"]
    eval_idx = np.flatnonzero(data.split.eval)

    if model_id == "M5":
        payload = torch.load(run_dir / "checkpoint.pt", weights_only=False)
        pred = predict_ridge(payload["model"], data, eval_idx)
    else:
        model = build_model(model_id, hidden=meta["hidden"], init_scale=meta["init_scale"])
        model.load_state_dict(torch.load(run_dir / "checkpoint.pt", weights_only=True))
        pred = predict_scores(model_id, model, data, eval_idx, np.arange(176))

    metrics = evaluate_predictions(data, pred, eval_idx)
    metrics["ranking"] = ranking_metrics(pred, data.labels[eval_idx], data.domains)
    metrics["run_id"] = meta["run_id"]
    metrics["model"] = model_id
    metrics["seed"] = meta["seed"]
    metrics["index_sha256"] = meta["index_sha256"]
    out = run_dir / "evaluation.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(run_dir / "predictions.npz", pred=pred, contexts=eval_idx)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
