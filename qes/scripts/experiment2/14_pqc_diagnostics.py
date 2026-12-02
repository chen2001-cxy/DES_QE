"""Read-only diagnosis of PQC V1 and audit of quantum-kernel interfaces."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.diagnostics import mean_abs_i2, mean_abs_i3

ROOT_DATA = ROOT / "reports/09_set_cache_full_088cac8d.npz"
MANIFEST = ROOT / "reports/experiment2/selection_manifest.json"


def load_predictions(info: dict) -> dict:
    out = {}
    for seed, run in info["runs"].items():
        d = np.load(ROOT / "reports/experiment2" / run["run_id"] / "predictions.npz")
        out[seed] = d
    return out


def cnot_delta(m1: dict, m2: dict) -> dict:
    out = {}
    for seed in m1:
        a = m1[seed]
        b = m2[seed]
        out[seed] = {}
        for k in (1, 2, 3):
            out[seed][k] = b[f"regret_k{k}"] - a[f"regret_k{k}"]
    return out


def main() -> int:
    cache = np.load(ROOT / ROOT_DATA, allow_pickle=True)
    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    pred_m1 = load_predictions(manifest["selected"]["M1"])
    pred_m2 = load_predictions(manifest["selected"]["M2"])
    deltas = cnot_delta(pred_m1, pred_m2)
    first = pred_m1["0"]
    contexts = first["contexts"]
    days = first["days"]
    ref_contexts = pred_m1["0"]["contexts"]
    ref_days = pred_m1["0"]["days"]
    for model, preds in (("M1", pred_m1), ("M2", pred_m2)):
        for seed, p in preds.items():
            if not np.array_equal(p["contexts"], ref_contexts):
                raise SystemExit(f"{model}/{seed} context order mismatch")
            if not np.array_equal(p["days"], ref_days):
                raise SystemExit(f"{model}/{seed} day order mismatch")
            for k in (1, 2, 3):
                if p[f"regret_k{k}"].shape != ref_contexts.shape:
                    raise SystemExit(f"{model}/{seed} regret shape mismatch")
    pool = cache["ctx"][contexts, 4].astype(int)
    high = mean_abs_i3(cache["labels"][contexts], cache["subsets"])
    high_i2 = mean_abs_i2(cache["labels"][contexts], cache["subsets"])

    seed_delta = {seed: np.mean([deltas[seed][k] for k in (1, 2, 3)], axis=0) for seed in deltas}
    delta = np.mean(list(seed_delta.values()), axis=0)
    delta_k = {str(k): np.mean([deltas[s][k] for s in deltas], axis=0) for k in (1, 2, 3)}

    order = np.argsort(-np.abs(delta))
    top = [{"context": int(contexts[i]), "day": int(days[i]), "pool": int(pool[i]),
            "delta_M2_minus_M1": float(delta[i]), "i3_mean_abs": float(high[i]),
            "i2_mean_abs": float(high_i2[i])}
           for i in order[:10]]
    pos = delta > 0
    top10 = order[:10]
    summary = {
        "n_contexts": int(len(delta)),
        "delta_mean": float(delta.mean()),
        "delta_median": float(np.median(delta)),
        "positive_contexts": int(pos.sum()),
        "positive_fraction": float(pos.mean()),
        "negative_contexts": int((delta < 0).sum()),
        "by_k": {k: {"mean": float(v.mean()), "positive": int((v > 0).sum())} for k, v in delta_k.items()},
        "by_pool": {str(p): {"mean": float(delta[pool == p].mean()), "positive": int((delta[pool == p] > 0).sum()),
                             "n": int((pool == p).sum())} for p in sorted(set(pool.tolist()))},
        "by_day": {str(d): {"mean": float(delta[days == d].mean()), "positive": int((delta[days == d] > 0).sum()),
                            "n": int((days == d).sum())} for d in sorted(set(days.tolist()))},
        "top10_abs_share": float(np.sum(np.abs(delta[top10])) / max(np.sum(np.abs(delta)), 1e-12)),
        "top_contexts": top,
        "same_order": {
            "k3_vs_i3_all": float(spearmanr(delta_k["3"], high).statistic),
            "k2_vs_i2_all": float(spearmanr(delta_k["2"], high_i2).statistic),
            "k3_vs_i3_by_pool": {str(p): float(spearmanr(delta_k["3"][pool == p], high[pool == p]).statistic)
                                  for p in sorted(set(pool.tolist()))},
            "k2_vs_i2_by_pool": {str(p): float(spearmanr(delta_k["2"][pool == p], high_i2[pool == p]).statistic)
                                  for p in sorted(set(pool.tolist()))},
            "n_per_pool": {str(p): int((pool == p).sum()) for p in sorted(set(pool.tolist()))},
        },
        "cross_order_reference": {
            "label": "cross-order aggregate reference only; not primary evidence",
            "mean_delta_vs_i3": float(spearmanr(delta, high).statistic),
        },
        "i3_mean_abs": float(high.mean()),
        "i2_mean_abs": float(high_i2.mean()),
    }

    # Existing comparative results; read-only.
    eval_summary = json.loads((ROOT / "reports/experiment2/evaluation_summary.json").read_text(encoding="utf-8"))
    comparators = {}
    for model in ("M1", "M2", "M3", "M4", "M5", "M6"):
        v = eval_summary["models"][model]
        comparators[model] = {"regret": v["mean_regret"]["mean"], "mae": v["mae"]["mean"]}
    pred_hashes = {}
    for model, preds in (("M1", pred_m1), ("M2", pred_m2)):
        for seed, p in preds.items():
            pred_hashes[f"{model}/{seed}"] = hashlib.sha256(
                (ROOT / "reports/experiment2" / manifest["selected"][model]["runs"][seed]["run_id"] / "predictions.npz").read_bytes()
            ).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    diagnosis = {
        "identity": {"cache": str(ROOT_DATA), "manifest": str(MANIFEST),
                     "cache_sha256": hashlib.sha256((ROOT / ROOT_DATA).read_bytes()).hexdigest(),
                     "manifest_sha256": hashlib.sha256((ROOT / MANIFEST).read_bytes()).hexdigest(),
                     "prediction_sha256": pred_hashes, "script_sha256": script_hash,
                     "diagnostics_module_sha256": hashlib.sha256((ROOT / "src/qe/quantum/diagnostics.py").read_bytes()).hexdigest(),
                     "evaluation_summary_sha256": hashlib.sha256((ROOT / "reports/experiment2/evaluation_summary.json").read_bytes()).hexdigest(),
                     "contexts": len(contexts), "days": sorted(set(days.tolist()))},
        "cnot": summary,
        "comparators": comparators,
        "pqc_vs_mlp_gap": float(eval_summary["models"]["M1"]["mean_regret"]["mean"]
                                - eval_summary["models"]["M3"]["mean_regret"]["mean"]),
        "interpretation": {
            "cnot_concentrated": bool(summary["positive_fraction"] >= 0.65 and summary["top10_abs_share"] >= 0.5),
            "same_order_association": {
                "k3_vs_i3": summary["same_order"]["k3_vs_i3_all"],
                "k2_vs_i2": summary["same_order"]["k2_vs_i2_all"],
                "note": "descriptive only; per-pool n=30 and signs differ",
            },
            "comparison_note": "M1 vs M3 share 6D input; M3 vs M6 differs in input, model structure and capacity, so it is not a controlled compression ablation.",
            "failure_source": "M1 remains worse than M3 with the same 6D input; the PQC learning/ranking gap is not explained by input information alone.",
        },
    }

    # QK-0 interface audit: counts and storage only; no kernel matrix computed.
    sizes = cache["masks"][0].sum(axis=1)
    seen = np.load(ROOT / "data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz",
                   allow_pickle=True)["seen"]
    train = np.load(ROOT / "data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz",
                    allow_pickle=True)["seen"]
    # Use split sizes from the experiment data interface for audit.
    from qe.quantum.experiment import load_experiment_data
    data = load_experiment_data(ROOT / ROOT_DATA)
    n_train = int(data.split.train.sum() * data.seen.sum())
    n_val = int(data.split.val.sum() * data.seen.sum())
    n_eval = int(data.split.eval.sum() * 176)
    qk0 = {
        "task": "same set utility, same split, same 176 candidates",
        "candidate_counts_by_k": {str(k): int((sizes == k).sum()) for k in (1, 2, 3)},
        "full_train_samples": n_train,
        "full_val_samples": n_val,
        "full_eval_samples": n_eval,
        "full_kernel_matrix_gib": float(n_train * n_train * 8 / 1024 ** 3),
        "proposed_qk0": {
            "train_samples": 512,
            "validation_samples": 256,
            "validation_contexts": 9,
            "validation_candidates_per_context": 176,
            "evaluation_contexts": 0,
            "orders": [1, 2, 3],
            "landmarks": 128,
            "rbf_gamma": "fitted on train samples only",
            "quantum_kernel": "two data-encoding rounds; QK-A no CNOT, QK-B CNOT between rounds; statevector fidelity",
            "classical_controls": ["RBF KRR", "polynomial KRR", "simple linear KRR baseline"],
            "kernel_diagnostics": ["off-diagonal mean/std", "effective rank", "target alignment", "storage", "time"],
        },
        "feature_options": {
            "six_dim_summary": "last, age, variability, degree, k/3, time_sin; direct PQC V1 comparator",
            "richer_option": "16 node features aggregated or set features; needs separate protocol and fair classical controls",
        },
    }
    result = {"diagnosis": diagnosis, "qk0_audit": qk0}
    out = ROOT / "reports/experiment2/diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pqc_v1_diagnosis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
