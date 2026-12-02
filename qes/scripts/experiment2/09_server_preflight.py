"""E2-S0 server preflight: environment, hashes, 1-epoch smoke, recovery and dry-run."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, make_run_id  # noqa: E402
from qe.quantum.grid import file_sha256, inspect_run  # noqa: E402
from qe.quantum.identity import candidate_hash  # noqa: E402
from qe.quantum.pqc import PQCConfig, PQCSetModel  # noqa: E402
from qe.quantum.train import evaluate_predictions, fit_ridge_model, predict_scores, train_neural  # noqa: E402


def memory_mb() -> float:
    try:
        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = Status(); s.dwLength = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullTotalPhys / (1024 * 1024)
    except Exception:
        return 0.0


def run_capture(cmd: list[str]) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return {"returncode": p.returncode, "stdout": p.stdout.strip()[:4000], "stderr": p.stderr.strip()[:2000]}
    except Exception as exc:
        return {"returncode": None, "error": str(exc)}


def gpu_info() -> dict:
    smi = run_capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                       "--format=csv,noheader"])
    return {"nvidia_smi": smi, "torch_cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available())}


def host_id() -> str:
    raw = f"{socket.gethostname()}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)[:80]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--host-id", default=None)
    args = parser.parse_args(argv)
    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["cache"]
    index_path = ROOT / cfg["index"]["path"]
    plan_path = ROOT / "reports/experiment2/grid_plan.json"
    hid = args.host_id or host_id()
    out = ROOT / "runs/experiment2/server_preflight" / hid
    out.mkdir(parents=True, exist_ok=False)

    env = {
        "host_id": hid, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "memory_mb": memory_mb(),
        "disk_free_gb": shutil.disk_usage(ROOT).free / (1024 ** 3),
        "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
        "pennylane": importlib.metadata.version("pennylane"),
        "pennylane_lightning": importlib.metadata.version("pennylane-lightning"),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "worktree_dirty": bool(subprocess.run(["git", "diff", "--quiet"], cwd=ROOT).returncode
                               or subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode),
        "gpu": gpu_info(),
    }
    env["pip_check"] = run_capture([sys.executable, "-m", "pip", "check"])

    expected = {"cache_sha256": cfg["cache_sha256"], "index_sha256": cfg["index"]["sha256"]}
    hashes = {
        "cache_sha256": qe_io.sha256_file(cache_path),
        "index_sha256": qe_io.sha256_file(index_path),
        "config_sha256": qe_io.sha256_file_normalized(cfg_path),
        "grid_plan_sha256": file_sha256(plan_path),
    }
    if hashes["cache_sha256"] != expected["cache_sha256"] or hashes["index_sha256"] != expected["index_sha256"]:
        raise SystemExit("cache/index hash mismatch")

    # 6-qubit forward/backward/Adam step
    circuit = PQCSetModel(PQCConfig(n_qubits=6, n_layers=2, ring=True, init_scale=0.01))
    x = torch.randn(2, 6, dtype=torch.float64)
    empty = torch.zeros(2, 6, dtype=torch.float64)
    opt = torch.optim.Adam(circuit.parameters(), lr=1e-3)
    loss = circuit(x, empty).sum()
    opt.zero_grad(); loss.backward(); opt.step()
    circuit_ok = bool(torch.isfinite(loss).item() and all(p.grad is not None for p in circuit.parameters()))

    data = load_experiment_data(cache_path, cfg["holdout"]["seed"], cfg["holdout"]["fraction"])
    rows = []
    for model_id in ("M1", "M2", "M3", "M4", "M6"):
        start = time.perf_counter()
        epochs = 3 if model_id in ("M1", "M2") else 1
        model, extra = train_neural(model_id, data, seed=0, epochs=epochs,
                                    batch_contexts=int(cfg["training"]["batch_contexts"]),
                                    lr=1e-3, hidden=32, init_scale=0.01, patience=15)
        elapsed = time.perf_counter() - start
        run_id = f"{model_id}_preflight"
        rdir = out / run_id
        rdir.mkdir()
        torch.save(model.state_dict(), rdir / "checkpoint.pt")
        val_idx = np.flatnonzero(data.split.val)
        pred = predict_scores(model_id, model, data, val_idx, np.arange(176)) * data.label_scale
        labels = data.labels[val_idx]
        seen_idx = np.flatnonzero(data.seen)
        val = evaluate_predictions(data, pred, val_idx, scaled=False)
        val["mean_regret_seen"] = float(np.mean(list(val["regret_seen"].values())))
        val["mean_regret_full"] = float(np.mean(list(val["regret_full"].values())))
        val["mae_seen"] = float(np.mean(np.abs(pred[:, seen_idx] - labels[:, seen_idx])))
        val["mae_full"] = float(np.mean(np.abs(pred - labels)))
        (rdir / "validation.json").write_text(json.dumps(val), encoding="utf-8")
        cand = candidate_hash(config_sha256=hashes["config_sha256"], cache_sha256=hashes["cache_sha256"],
                              index_sha256=hashes["index_sha256"], lr=1e-3, init_scale=0.01,
                              hidden=32, alpha=1.0, epochs=1, batch_contexts=8)
        meta = {"run_id": run_id, "model": model_id, "candidate_hash": cand, "seed": 0,
                **hashes, "checkpoint_sha256": file_sha256(rdir / "checkpoint.pt"),
                "validation": val}
        (rdir / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        row = {"run_id": run_id, "model": model_id, "candidate_hash": cand, "seed": 0}
        stable = None
        if model_id in ("M1", "M2") and len(extra["history"]) > 1:
            stable = float(np.mean([h["seconds"] for h in extra["history"][1:]]))
        rows.append({"model": model_id, "epochs": epochs, "seconds": elapsed, "stable_epoch_seconds": stable,
                     "recovery": inspect_run(rdir, row, {"config_sha256": hashes["config_sha256"],
                                                         "cache_sha256": hashes["cache_sha256"],
                                                         "index_sha256": hashes["index_sha256"]})})

    start = time.perf_counter()
    ridge = fit_ridge_model(data, alpha=1.0)
    rid = out / "M5_preflight"
    rid.mkdir()
    torch.save({"alpha": 1.0, "model": ridge}, rid / "checkpoint.pt")
    (rid / "validation.json").write_text("{}", encoding="utf-8")
    cand5 = candidate_hash(config_sha256=hashes["config_sha256"], cache_sha256=hashes["cache_sha256"],
                           index_sha256=hashes["index_sha256"], lr=0.0, init_scale=0.0,
                           hidden=32, alpha=1.0, epochs=150, batch_contexts=8)
    (rid / "run_meta.json").write_text(json.dumps(
        {"run_id": "M5_preflight", "model": "M5", "candidate_hash": cand5, "seed": None,
         **hashes, "checkpoint_sha256": file_sha256(rid / "checkpoint.pt")}), encoding="utf-8")
    rows.append({"model": "M5", "seconds": time.perf_counter() - start,
                 "recovery": inspect_run(rid, {"run_id": "M5_preflight", "model": "M5",
                                               "candidate_hash": cand5, "seed": None},
                                       {"config_sha256": hashes["config_sha256"],
                                        "cache_sha256": hashes["cache_sha256"],
                                        "index_sha256": hashes["index_sha256"]})})

    dry = run_capture([sys.executable, "scripts/experiment2/08_run_grid.py"])
    report = {"environment": env, "hashes": hashes, "circuit_ok": circuit_ok,
              "models": rows, "grid_dry_run": dry,
              "all_recovery_complete": all(r["recovery"] == "complete" for r in rows)}
    (out / "server_preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_recovery_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
