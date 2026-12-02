"""Resumable 96-run execution with atomic status, per-run logs and interrupt handling."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import yaml  # noqa: E402

from qe import io as qe_io  # noqa: E402
from qe.quantum.grid import inspect_run, plan_identity  # noqa: E402

STATUS = ROOT / "reports/experiment2/grid_status.json"
LOG = ROOT / "reports/experiment2/grid_execution.log"
LOGDIR = ROOT / "runs/experiment2/logs"
INTERRUPTED = False


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def log_event(message: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{now()} {message}\n")


def command_log(cmd: list[str], rc, elapsed, run_id, state) -> None:
    log_event(f"run={run_id} rc={rc} elapsed={elapsed:.3f}s state={state} cmd={' '.join(cmd)}")


def on_signal(signum, frame):
    global INTERRUPTED
    INTERRUPTED = True
    log_event(f"interrupt received signum={signum}; will stop after current run")


def status_payload(rows, state, current=None, started_at=None) -> dict:
    return {
        "planned": len(rows),
        "done": state["done"],
        "pending": state["pending"],
        "current_run": current,
        "failed": state["failed"],
        "incomplete_existing_run": state["incomplete_existing_run"],
        "started_at": started_at,
        "updated_at": now(),
        "elapsed_seconds": round(time.time() - state["t0"], 3),
        "scope_models": state.get("scope_models"),
    }


def main(argv=None) -> int:
    global INTERRUPTED
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="reports/experiment2/grid_plan.json")
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--models", default=None, help="comma-separated model filter")
    parser.add_argument("--max-minutes", type=float, default=None, help="stop starting new runs after N minutes")
    args = parser.parse_args(argv)
    scope = {m.strip() for m in args.models.split(",")} if args.models else None
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    rows = plan["runs"]
    if len(rows) != 96:
        raise SystemExit("grid plan is not 96 runs")
    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    identity = {
        "config_sha256": qe_io.sha256_file_normalized(cfg_path),
        "cache_sha256": cfg["cache_sha256"],
        "index_sha256": cfg["index"]["sha256"],
    }
    if plan_identity(plan) != identity:
        raise SystemExit("planned identity no longer matches current config/cache/index")
    deadline = time.time() + args.max_minutes * 60 if args.max_minutes else None
    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_signal)

    state = {"done": [], "pending": [], "failed": [], "incomplete_existing_run": [],
             "t0": time.time(), "scope_models": sorted(scope) if scope else None}
    started_at = now()
    for row in rows:
        state_full = inspect_run(ROOT / row["run_dir"], row, identity)
        if state_full == "complete":
            state["done"].append(row["run_id"])
        elif state_full == "missing":
            state["pending"].append(row["run_id"])
        else:
            state["incomplete_existing_run"].append(row["run_id"])
    if args.execute:
        atomic_json(STATUS, status_payload(rows, state, started_at=started_at))
    eligible = [r for r in rows if scope is None or r["model"] in scope]
    print(f"planned={len(rows)} eligible={len(eligible)} done={len(state['done'])} "
          f"pending={len(state['pending'])} incomplete={len(state['incomplete_existing_run'])}")
    if state["incomplete_existing_run"]:
        log_event(f"incomplete_existing_run={state['incomplete_existing_run']}")
        if args.execute:
            atomic_json(STATUS, status_payload(rows, state, started_at=started_at))
        return 1
    if not args.execute:
        print("dry-run only; pass --execute to train pending runs")
        return 0

    LOGDIR.mkdir(parents=True, exist_ok=True)
    for run_id in list(state["pending"]):
        if deadline is not None and time.time() >= deadline:
            log_event("max-minutes deadline reached; stopping before next run")
            break
        row = next(r for r in rows if r["run_id"] == run_id)
        if scope is not None and row["model"] not in scope:
            continue
        if INTERRUPTED:
            log_event(f"stopped before {run_id}")
            break
        state["pending"].remove(run_id)
        atomic_json(STATUS, status_payload(rows, state, current=run_id, started_at=started_at))
        cmd = [sys.executable, "scripts/experiment2/02_train_pqc_v1.py",
               "--model", row["model"], "--epochs", str(row["hyper"]["epochs"]),
               "--lr", str(row["hyper"]["lr"]), "--init-scale", str(row["hyper"]["init_scale"]),
               "--hidden", str(row["hyper"]["hidden"]), "--alpha", str(row["hyper"]["alpha"])]
        if row["seed"] is not None:
            cmd += ["--seed", str(row["seed"])]
        out_path = LOGDIR / f"{run_id}.stdout.log"
        err_path = LOGDIR / f"{run_id}.stderr.log"
        start = time.perf_counter()
        with out_path.open("w", encoding="utf-8") as out, err_path.open("w", encoding="utf-8") as err:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=err)
            try:
                rc = proc.wait()
            except KeyboardInterrupt:
                INTERRUPTED = True
                proc.terminate()
                rc = proc.wait()
        elapsed = time.perf_counter() - start
        state_full = inspect_run(ROOT / row["run_dir"], row, identity)
        run_dir = ROOT / row["run_dir"]
        if run_dir.exists():
            for name in ("stdout.log", "stderr.log"):
                src = LOGDIR / f"{run_id}.{name.split('.')[0]}.log"
                if src.exists():
                    shutil.copy2(src, run_dir / name)
        command_log(cmd, rc, elapsed, run_id, state_full)
        current = None
        if state_full == "complete" and rc == 0:
            state["done"].append(run_id)
        elif state_full == "incomplete":
            state["incomplete_existing_run"].append(run_id)
        elif INTERRUPTED:
            state["pending"].append(run_id)
        else:
            state["failed"].append(run_id)
        atomic_json(STATUS, status_payload(rows, state, current=current, started_at=started_at))
        if rc != 0 or state_full != "complete":
            break
    atomic_json(STATUS, status_payload(rows, state, started_at=started_at))
    return 0 if not state["failed"] and not state["incomplete_existing_run"] and not INTERRUPTED else 1


if __name__ == "__main__":
    raise SystemExit(main())
