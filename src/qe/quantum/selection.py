"""Validation-only model selection and manifest construction."""

from __future__ import annotations

import json
from pathlib import Path

MODELS = ("M1", "M2", "M3", "M4", "M5", "M6")


def _expected_seeds(model: str, seeds) -> set:
    return {"deterministic"} if model == "M5" else {str(s) for s in seeds}


def _best(candidates: list[dict]):
    """Tie rule: regret within 1e-6 -> validation MAE -> candidate hash."""
    low = min(c["score"] for c in candidates)
    near = [c for c in candidates if c["score"] - low < 1e-6]
    return min(near, key=lambda c: (c["mae"], c["candidate_hash"]))


def select_manifest(records: list[dict], seeds=(0, 1, 2), cstar_pool=("M4", "M5", "M6")) -> dict:
    for rec in records:
        rec.setdefault("seed_key", "deterministic" if rec.get("seed") is None else str(rec["seed"]))
        rec["candidate_hash"] = rec.get("candidate_hash") or rec.get("trial_hash")
    by_model = {m: [r for r in records if r["model"] == m] for m in MODELS}
    missing = [m for m, rows in by_model.items() if not rows]
    if missing:
        raise ValueError(f"missing model runs: {missing}")
    selected = {}
    for model in MODELS:
        expected = _expected_seeds(model, seeds)
        groups = {}
        for rec in by_model[model]:
            groups.setdefault(rec["candidate_hash"], {})[rec["seed_key"]] = rec
        complete = {c: rows for c, rows in groups.items() if set(rows) == expected}
        if not complete:
            raise ValueError(f"{model} has no complete candidate across seeds")
        candidates = []
        for cand, rows in complete.items():
            vals = list(rows.values())
            candidates.append({
                "candidate_hash": cand,
                "score": sum(r["validation"]["mean_regret_seen"] for r in vals) / len(vals),
                "mae": sum(r["validation"]["mae_seen"] for r in vals) / len(vals),
                "hyper": {key: vals[0].get(key) for key in ("lr", "init_scale", "hidden", "alpha", "epochs", "batch_contexts")},
                "runs": rows,
            })
        best = _best(candidates)
        selected[model] = best

    m1_cand = selected["M1"]["candidate_hash"]
    m2_rec = next((r for r in by_model["M2"] if r["candidate_hash"] == m1_cand), None)
    if m2_rec is None:
        raise ValueError("M2 lacks the selected M1 candidate")
    m2_expected = _expected_seeds("M2", seeds)
    m2_rows = [r for r in by_model["M2"] if r["candidate_hash"] == m1_cand]
    if {r["seed_key"] for r in m2_rows} != m2_expected:
        raise ValueError("M2 selected candidate is incomplete")
    selected["M2"] = {
        "candidate_hash": m1_cand,
        "score": sum(r["validation"]["mean_regret_seen"] for r in m2_rows) / len(m2_rows),
        "mae": sum(r["validation"]["mae_seen"] for r in m2_rows) / len(m2_rows),
        "hyper": {key: m2_rows[0].get(key) for key in ("lr", "init_scale", "hidden", "alpha", "epochs", "batch_contexts")},
        "runs": {r["seed_key"]: r for r in m2_rows},
        "paired_with": "M1",
        "selection_note": "candidate copied from M1; validation metrics are M2's own",
    }

    candidates = [{"model": m, **selected[m]} for m in cstar_pool]
    cstar_best = _best(candidates)
    cstar_model = cstar_best["model"]
    cstar = cstar_best["candidate_hash"]
    out = {"selected": {}, "cstar": cstar_model, "cstar_candidate_hash": cstar}
    for model, sel in selected.items():
        out["selected"][model] = {
            "candidate_hash": sel["candidate_hash"],
            "validation_mean_regret_seen": sel["score"],
            "validation_mae_seen": sel["mae"],
            "hyperparameters": sel["hyper"],
            "runs": {seed: {"run_id": r["run_id"], "checkpoint_sha256": r["checkpoint_sha256"],
                            "validation_mean_regret_seen": r["validation"]["mean_regret_seen"],
                            "validation_mae_seen": r["validation"]["mae_seen"]}
                     for seed, r in sorted(sel["runs"].items())},
        }
        if "paired_with" in sel:
            out["selected"][model]["paired_with"] = sel["paired_with"]
            out["selected"][model]["selection_note"] = sel["selection_note"]
    return out


def write_manifest(path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
