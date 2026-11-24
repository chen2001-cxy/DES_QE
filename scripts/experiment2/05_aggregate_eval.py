"""Aggregate selected PQC V1 evaluations and paired day-block intervals."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.quantum.reporting import paired_day_block_bootstrap  # noqa: E402


def load_runs(manifest: dict, root: Path) -> dict:
    out = {}
    for model, info in manifest["selected"].items():
        per_seed = {}
        for seed, run in info["runs"].items():
            rdir = root / run["run_id"]
            metrics = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            pred = np.load(rdir / "predictions.npz")
            per_seed[seed] = {
                "metrics": metrics,
                "regret": (pred["regret_k1"] + pred["regret_k2"] + pred["regret_k3"]) / 3.0,
                "days": pred["days"],
            }
        out[model] = per_seed
    return out


def mean_std(values):
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    a = np.asarray(clean, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)), "per_seed": [float(x) for x in clean]}


def nested_mean_std(per_seed_values: list[dict]) -> dict:
    def agg(values):
        if isinstance(values[0], dict):
            return {k: agg([v[k] for v in values]) for k in values[0]}
        return mean_std(values)
    return agg(per_seed_values)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="reports/experiment2/selection_manifest.json")
    parser.add_argument("--runs", default="reports/experiment2")
    parser.add_argument("--out", default="reports/experiment2/evaluation_summary.json")
    parser.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args(argv)
    manifest = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    runs = load_runs(manifest, ROOT / args.runs)
    cstar = manifest["cstar"]
    summary = {"cstar": cstar, "models": {}, "paired": {}}
    for model, seeds in runs.items():
        vals = list(seeds.values())
        summary["models"][model] = {
            "seeds": sorted(seeds),
            "mean_regret": mean_std([v["regret"].mean() for v in vals]),
            "mae": mean_std([v["metrics"]["mae"] for v in vals]),
            "per_k": nested_mean_std([v["metrics"]["per_k"] for v in vals]),
            "top1": nested_mean_std([v["metrics"]["top1"] for v in vals]),
            "ranking": nested_mean_std([v["metrics"]["ranking"] for v in vals]),
        }
    for reference in ("M3", cstar):
        if reference not in runs:
            continue
        base = np.mean([s["regret"] for s in runs[reference].values()], axis=0)
        days = next(iter(runs[reference].values()))["days"]
        for model, seeds in runs.items():
            if model == reference:
                continue
            arr = np.mean([s["regret"] for s in seeds.values()], axis=0)
            diff = base - arr
            per_seed = {}
            for seed, seed_run in seeds.items():
                ref_run = runs[reference].get(seed) or runs[reference].get("deterministic")
                if ref_run is None:
                    continue
                per_seed[seed] = float((ref_run["regret"] - seed_run["regret"]).mean())
            summary["paired"][f"{model}_vs_{reference}"] = {
                "reference": reference,
                "delta_R": float(diff.mean()),
                "per_seed_delta_R": per_seed,
                "positive_seeds": int(sum(v > 0 for v in per_seed.values())),
                "bootstrap": paired_day_block_bootstrap(diff, days, reps=args.reps),
                "daily": {str(int(d)): float(diff[days == d].mean()) for d in sorted(set(days.tolist()))},
            }
    (ROOT / args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
