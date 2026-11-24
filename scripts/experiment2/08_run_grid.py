"""Resumable execution of the frozen 96-run grid; never runs evaluation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe import io as qe_io  # noqa: E402
from qe.quantum.grid import inspect_run, plan_identity  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="reports/experiment2/grid_plan.json")
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    rows = plan["runs"]
    if len(rows) != 96:
        raise SystemExit("grid plan is not 96 runs")
    cfg_path = ROOT / args.config
    import yaml
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    identity = {
        "config_sha256": qe_io.sha256_file_normalized(cfg_path),
        "cache_sha256": cfg["cache_sha256"],
        "index_sha256": cfg["index"]["sha256"],
    }
    if plan_identity(plan) != identity:
        raise SystemExit("planned identity no longer matches current config/cache/index")

    status = {"done": [], "pending": [], "incomplete_existing_run": [], "failed": [], "identity": identity}
    for row in rows:
        state = inspect_run(ROOT / row["run_dir"], row, identity)
        if state == "complete":
            status["done"].append(row["run_id"])
        elif state == "missing":
            status["pending"].append(row["run_id"])
        else:
            status["incomplete_existing_run"].append(row["run_id"])
    print(f"planned={len(rows)} done={len(status['done'])} pending={len(status['pending'])} "
          f"incomplete={len(status['incomplete_existing_run'])}")
    if status["incomplete_existing_run"]:
        (ROOT / "reports/experiment2/grid_status.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        print("incomplete_existing_run: refusing to overwrite/delete; inspect manually")
        return 1
    if not args.execute:
        print("dry-run only; pass --execute to train pending runs")
        return 0

    for run_id in list(status["pending"]):
        row = next(r for r in rows if r["run_id"] == run_id)
        cmd = [sys.executable, "scripts/experiment2/02_train_pqc_v1.py",
               "--model", row["model"], "--epochs", str(row["hyper"]["epochs"]),
               "--lr", str(row["hyper"]["lr"]), "--init-scale", str(row["hyper"]["init_scale"]),
               "--hidden", str(row["hyper"]["hidden"]), "--alpha", str(row["hyper"]["alpha"])]
        if row["seed"] is not None:
            cmd += ["--seed", str(row["seed"])]
        result = subprocess.run(cmd, cwd=ROOT)
        state = inspect_run(ROOT / row["run_dir"], row, identity)
        if result.returncode != 0:
            status["failed"].append(run_id)
            break
        if state != "complete":
            status["incomplete_existing_run"].append(run_id)
            break
        status["pending"].remove(run_id)
        status["done"].append(run_id)
    (ROOT / "reports/experiment2/grid_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if not status["failed"] and not status["incomplete_existing_run"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
