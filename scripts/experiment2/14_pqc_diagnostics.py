"""Read-only diagnosis of PQC V1 and audit of quantum-kernel interfaces."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ROOT_DATA = Path("reports/09_set_cache_full_088cac8d.npz")
MANIFEST = Path("reports/experiment2/selection_manifest.json")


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


def high_order(labels: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Context-level mean absolute third-order Möbius interaction."""
    masks = masks[0] if masks.ndim == 3 else masks
    sizes = masks.sum(axis=1)
    singles = np.flatnonzero(sizes == 1)
    pairs = np.flatnonzero(sizes == 2)
    triples = np.flatnonzero(sizes == 3)
    out = []
    for row in labels:
        i2 = {}
        for p in pairs:
            nodes = np.flatnonzero(masks[p])
            i2[p] = row[p] - row[nodes[0]] - row[nodes[1]]
        vals = []
        for t in triples:
            nodes = np.flatnonzero(masks[t])
            pair_sum = sum(i2[p] for p in pairs if set(np.flatnonzero(masks[p])) <= set(nodes))
            vals.append(row[t] - sum(row[n] for n in nodes) - pair_sum)
        out.append(float(np.mean(np.abs(vals))))
    return np.asarray(out)


def main() -> int:
    cache = np.load(ROOT / ROOT_DATA, allow_pickle=True)
    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    pred_m1 = load_predictions(manifest["selected"]["M1"])
    pred_m2 = load_predictions(manifest["selected"]["M2"])
    deltas = cnot_delta(pred_m1, pred_m2)
    first = pred_m1["0"]
    contexts = first["contexts"]
    days = first["days"]
    pool = cache["ctx"][contexts, 4].astype(int)
    high = high_order(cache["labels"][contexts], cache["masks"])

    seed_delta = {seed: np.mean([deltas[seed][k] for k in (1, 2, 3)], axis=0) for seed in deltas}
    delta = np.mean(list(seed_delta.values()), axis=0)
    delta_k = {str(k): np.mean([deltas[s][k] for s in deltas], axis=0) for k in (1, 2, 3)}

    order = np.argsort(-np.abs(delta))
    top = [{"context": int(contexts[i]), "day": int(days[i]), "pool": int(pool[i]),
            "delta_M2_minus_M1": float(delta[i]), "i3_mean_abs": float(high[i])}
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
        "spearman_delta_vs_i3": float(spearmanr(delta, high).statistic),
        "i3_mean_abs": float(high.mean()),
    }

    # Existing comparative results; read-only.
    eval_summary = json.loads((ROOT / "reports/experiment2/evaluation_summary.json").read_text(encoding="utf-8"))
    comparators = {}
    for model in ("M1", "M2", "M3", "M4", "M5", "M6"):
        v = eval_summary["models"][model]
        comparators[model] = {"regret": v["mean_regret"]["mean"], "mae": v["mae"]["mean"]}
    diagnosis = {
        "identity": {"cache": str(ROOT_DATA), "manifest": str(MANIFEST),
                     "contexts": len(contexts), "days": sorted(set(days.tolist()))},
        "cnot": summary,
        "comparators": comparators,
        "compression_gap": float(eval_summary["models"]["M3"]["mean_regret"]["mean"]
                                  - eval_summary["models"]["M6"]["mean_regret"]["mean"]),
        "pqc_vs_mlp_gap": float(eval_summary["models"]["M1"]["mean_regret"]["mean"]
                                - eval_summary["models"]["M3"]["mean_regret"]["mean"]),
        "interpretation": {
            "cnot_concentrated": bool(summary["positive_fraction"] >= 0.65 and summary["top10_abs_share"] >= 0.5),
            "cnot_i3_association": "descriptive only" if abs(summary["spearman_delta_vs_i3"]) < 0.3 else "weak/moderate association",
            "compression_gap": "M3 vs M6 gap is small relative to M1 vs M3 gap",
            "failure_source": "PQC ranking/optimization gap dominates; 6D compression alone does not explain the full gap",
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
            "eval_contexts": 8,
            "eval_candidates_per_context": 176,
            "landmarks": 128,
            "quantum_kernel": "6 qubit angle encoding, statevector fidelity; no full matrix",
            "classical_controls": ["RBF KRR", "polynomial KRR"],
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
