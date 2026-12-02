"""Manifest-driven evaluation runner; dry-run by default, never trains."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402

STATUS = ROOT / "reports/experiment2/evaluation_status.json"
LOG = ROOT / "reports/experiment2/evaluation_execution.log"
LOGDIR = ROOT / "reports/experiment2/eval_logs"


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(payload):
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATUS)


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{now()} {msg}\n")


def complete(run_id, model, seed, ckpt, manifest_hash):
    rdir = ROOT / "reports/experiment2" / run_id
    mp = rdir / "metrics.json"
    pp = rdir / "predictions.npz"
    if not mp.exists() or not pp.exists():
        return False
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
        if m.get("predictions_sha256") != qe_io.sha256_file(pp):
            return False
        return (m.get("run_id") == run_id and m.get("model") == model
                and m.get("seed") == seed and m.get("checkpoint_sha256") == ckpt
                and m.get("selection_manifest_sha256") == manifest_hash)
    except Exception:
        return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="reports/experiment2/selection_manifest.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args(argv)
    manifest_path = ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = qe_io.sha256_file(manifest_path)
    rows = []
    for model, info in manifest["selected"].items():
        for seed, run in info["runs"].items():
            rows.append({"run_id": run["run_id"], "model": model, "seed": seed,
                         "checkpoint_sha256": run["checkpoint_sha256"]})
    if len(rows) != 16:
        raise SystemExit(f"expected 16 checkpoints, got {len(rows)}")
    done, pending, incomplete = [], [], []
    for row in rows:
        seed = None if row["seed"] == "deterministic" else int(row["seed"])
        if complete(row["run_id"], row["model"], seed, row["checkpoint_sha256"], manifest_hash):
            done.append(row["run_id"])
        elif (ROOT / "reports/experiment2" / row["run_id"]).exists():
            incomplete.append(row["run_id"])
        else:
            pending.append(row["run_id"])
    state = {"planned": 16, "done": done, "pending": pending,
             "incomplete_existing_run": incomplete, "failed": [], "started_at": now(), "updated_at": now()}
    atomic(state)
    print(f"planned=16 done={len(done)} pending={len(pending)} incomplete={len(incomplete)}")
    if incomplete:
        raise SystemExit("incomplete evaluation output exists; refusing overwrite")
    if not args.execute:
        print("dry-run only; pass --execute to evaluate pending checkpoints")
        return 0
    LOGDIR.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes else None
    for run_id in list(pending):
        if deadline is not None and time.time() >= deadline:
            log("max-minutes deadline reached")
            break
        row = next(r for r in rows if r["run_id"] == run_id)
        out = LOGDIR / f"{run_id}.stdout.log"
        err = LOGDIR / f"{run_id}.stderr.log"
        cmd = [sys.executable, "scripts/experiment2/03_evaluate_pqc_v1.py",
               "--manifest", str(manifest_path), "--run-id", run_id]
        with out.open("w", encoding="utf-8") as o, err.open("w", encoding="utf-8") as e:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=o, stderr=e).returncode
        seed = None if row["seed"] == "deterministic" else int(row["seed"])
        ok = complete(run_id, row["model"], seed, row["checkpoint_sha256"], manifest_hash)
        log(f"run={run_id} rc={rc} complete={ok}")
        state["updated_at"] = now()
        if ok:
            state["done"].append(run_id)
            state["pending"].remove(run_id)
        else:
            state["failed"].append(run_id)
            atomic(state)
            break
        atomic(state)
    return 0 if not state["failed"] and not state["incomplete_existing_run"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
