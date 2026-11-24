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


def checkpoint_ok(run_dir: Path) -> bool:
    meta = run_dir / "run_meta.json"
    ckpt = run_dir / "checkpoint.pt"
    if not meta.exists() or not ckpt.exists():
        return False
    data = json.loads(meta.read_text(encoding="utf-8"))
    return data.get("checkpoint_sha256") == qe_io.sha256_file(ckpt)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="reports/experiment2/grid_plan.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    rows = plan["runs"]
    if len(rows) != 96:
        raise SystemExit("grid plan is not 96 runs")
    done, pending = [], []
    for row in rows:
        run_dir = ROOT / row["run_dir"]
        (done if checkpoint_ok(run_dir) else pending).append(row)
    print(f"planned={len(rows)} done={len(done)} pending={len(pending)}")
    if not args.execute:
        print("dry-run only; pass --execute to train pending runs")
        return 0
    status = {"done": [r["run_id"] for r in done], "failed": []}
    for row in pending:
        cmd = [sys.executable, "scripts/experiment2/02_train_pqc_v1.py",
               "--model", row["model"], "--epochs", str(row["hyper"]["epochs"]),
               "--lr", str(row["hyper"]["lr"]), "--init-scale", str(row["hyper"]["init_scale"]),
               "--hidden", str(row["hyper"]["hidden"]), "--alpha", str(row["hyper"]["alpha"])]
        if row["seed"] is not None:
            cmd += ["--seed", str(row["seed"])]
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            status["failed"].append(row["run_id"])
            break
        status["done"].append(row["run_id"])
        (ROOT / "reports/experiment2/grid_status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
    (ROOT / "reports/experiment2/grid_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return 0 if not status["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
