"""Generic local/server runtime preflight; does not train or evaluate."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import yaml  # noqa: E402

from qe import io as qe_io  # noqa: E402
from qe.quantum.grid import file_sha256, inspect_run, plan_identity  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--host-id", default=None)
    args = parser.parse_args(argv)
    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    plan = json.loads((ROOT / "reports/experiment2/grid_plan.json").read_text(encoding="utf-8"))
    identity = {"config_sha256": qe_io.sha256_file_normalized(cfg_path),
                "cache_sha256": cfg["cache_sha256"],
                "index_sha256": cfg["index"]["sha256"]}
    if plan_identity(plan) != identity:
        raise SystemExit("grid plan identity mismatch")
    host = args.host_id or socket.gethostname()
    out = ROOT / "runs/experiment2/runtime_preflight" / host
    out.mkdir(parents=True, exist_ok=True)

    states = {"complete": 0, "pending": 0, "incomplete": 0, "missing": 0}
    for row in plan["runs"]:
        s = inspect_run(ROOT / row["run_dir"], row, identity)
        states["pending" if s == "missing" else s] += 1
    write_test = out / ".write_test"
    write_test.write_text("ok", encoding="utf-8")
    writable = write_test.read_text(encoding="utf-8") == "ok"
    write_test.unlink()

    dry = subprocess.run([sys.executable, "scripts/experiment2/08_run_grid.py"],
                         cwd=ROOT, capture_output=True, text=True)
    report = {
        "host": host, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": sys.version,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip(),
        "worktree_dirty": bool(subprocess.run(["git", "diff", "--quiet"], cwd=ROOT).returncode
                               or subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode),
        "python_version": platform.python_version(),
        "torch": __import__("torch").__version__,
        "pennylane": __import__("pennylane").__version__,
        "hashes": {**identity, "grid_plan_sha256": file_sha256(ROOT / "reports/experiment2/grid_plan.json")},
        "disk_free_gb": shutil.disk_usage(ROOT).free / (1024 ** 3),
        "output_writable": writable,
        "run_states": states,
        "dry_run": {"returncode": dry.returncode, "stdout": dry.stdout.strip(), "stderr": dry.stderr.strip()},
    }
    (out / "runtime_preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if writable and dry.returncode == 0 and states["incomplete"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
