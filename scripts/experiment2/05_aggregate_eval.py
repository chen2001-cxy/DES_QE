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
            per_seed[int(seed)] = {
                "metrics": metrics,
                "regret": (pred["regret_k1"] + pred["regret_k2"] + pred["regret_k3"]) / 3.0,
                "days": pred["days"],
            }
        out[model] = per_seed
    return out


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
        seed_list = list(seeds.values())
        regrets = np.stack([s["regret"] for s in seed_list])
        days = seed_list[0]["days"]
        summary["models"][model] = {
            "seeds": sorted(seeds),
            "mean_regret": float(regrets.mean()),
            "per_seed_mean_regret": {str(s): float(v["regret"].mean()) for s, v in seeds.items()},
            "mae": float(np.mean([s["metrics"]["mae"] for s in seed_list])),
            "per_k": seed_list[0]["metrics"].get("per_k"),
            "top1": seed_list[0]["metrics"].get("top1"),
        }
    base = np.mean([s["regret"] for s in runs[cstar].values()], axis=0)
    for model, seeds in runs.items():
        if model == cstar:
            continue
        arr = np.mean([s["regret"] for s in seeds.values()], axis=0)
        diff = base - arr  # positive means model better than C*
        summary["paired"][f"{model}_vs_{cstar}"] = {
            "delta_R": float(diff.mean()),
            "bootstrap": paired_day_block_bootstrap(diff, days, reps=args.reps),
            "daily": {str(int(d)): float(diff[days == d].mean()) for d in sorted(set(days.tolist()))},
        }
    (ROOT / args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
