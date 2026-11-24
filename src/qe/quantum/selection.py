"""Validation-only model selection and manifest construction."""

from __future__ import annotations

import json


def select_manifest(records: list[dict], seeds=(0, 1, 2), cstar_pool=("M4", "M5", "M6")) -> dict:
    """records: run metadata plus validation.mean_regret_full."""
    by_model = {}
    for rec in records:
        by_model.setdefault(rec["model"], []).append(rec)

    selected = {}
    for model, rows in by_model.items():
        trials = {}
        for rec in rows:
            trials.setdefault(rec["trial_hash"], {})[rec["seed"]] = rec
        expected = {None} if model == "M5" else set(seeds)
        complete = {t: v for t, v in trials.items() if set(v) == expected}
        if not complete:
            continue
        trial = min(complete, key=lambda t: sum(r["validation"]["mean_regret_full"] for r in complete[t].values()) / len(expected))
        rows_t = complete[trial]
        score = sum(r["validation"]["mean_regret_full"] for r in rows_t.values()) / len(expected)
        selected[model] = {
            "trial_hash": trial, "validation_mean_regret_full": score,
            "runs": {str(s): {"run_id": r["run_id"], "checkpoint_sha256": r["checkpoint_sha256"]}
                     for s, r in sorted(rows_t.items(), key=lambda kv: str(kv[0]))},
        }

    if "M1" in selected:
        m1_trial = selected["M1"]["trial_hash"]
        if "M2" in by_model:
            m2_rows = [r for r in by_model["M2"] if r["trial_hash"] == m1_trial]
            if {r["seed"] for r in m2_rows} != set(seeds):
                raise ValueError("M2 has no complete run set with the selected M1 trial")
            selected["M2"] = {
                "trial_hash": m1_trial,
                "validation_mean_regret_full": selected["M1"]["validation_mean_regret_full"],
                "paired_with": "M1",
                "runs": {str(r["seed"]): {"run_id": r["run_id"], "checkpoint_sha256": r["checkpoint_sha256"]}
                         for r in sorted(m2_rows, key=lambda r: r["seed"])},
            }

    candidates = [m for m in cstar_pool if m in selected]
    if not candidates:
        raise ValueError("no complete M4-M6 candidate for C*")
    cstar = min(candidates, key=lambda m: (selected[m]["validation_mean_regret_full"], m))
    return {"selected": selected, "cstar": cstar}


def write_manifest(path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
