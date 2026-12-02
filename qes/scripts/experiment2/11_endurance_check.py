"""20-epoch M1 endurance check in an isolated runtime_preflight run dir."""

from __future__ import annotations

import argparse
import ctypes
import json
import socket
import time
import tracemalloc
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data  # noqa: E402
from qe.quantum.grid import file_sha256  # noqa: E402
from qe.quantum.train import evaluate_predictions, predict_scores, train_neural  # noqa: E402


def peak_mb() -> float:
    try:
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        s = PMC(); s.cb = ctypes.sizeof(PMC)
        k = ctypes.WinDLL("kernel32"); p = ctypes.WinDLL("psapi")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(s), s.cb)
        return s.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        return tracemalloc.get_traced_memory()[1] / (1024 * 1024) if tracemalloc.is_tracing() else 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--host-id", default=None)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cache = ROOT / cfg["cache"]
    data = load_experiment_data(cache, cfg["holdout"]["seed"], cfg["holdout"]["fraction"])
    host = args.host_id or socket.gethostname()
    out = ROOT / "runs/experiment2/runtime_preflight" / host / "endurance_M1"
    out.mkdir(parents=True, exist_ok=True)
    tracemalloc.start()
    start = time.perf_counter()
    model, extra = train_neural("M1", data, seed=0, epochs=args.epochs, batch_contexts=8,
                                lr=1e-3, hidden=32, init_scale=0.01, patience=100)
    elapsed = time.perf_counter() - start
    mem = peak_mb()
    torch.save(model.state_dict(), out / "checkpoint.pt")
    val_idx = np.flatnonzero(data.split.val)
    pred = predict_scores("M1", model, data, val_idx, np.arange(176))
    val = evaluate_predictions(data, pred, val_idx, scaled=True)
    val["mean_regret_seen"] = float(np.mean(list(val["regret_seen"].values())))
    val["mean_regret_full"] = float(np.mean(list(val["regret_full"].values())))
    (out / "validation.json").write_text(json.dumps(val), encoding="utf-8")
    report = {
        "host": host, "model": "M1", "epochs": args.epochs,
        "epochs_completed": len(extra["history"]),
        "epoch_seconds": [h["seconds"] for h in extra["history"]],
        "stable_epoch_seconds": float(np.mean([h["seconds"] for h in extra["history"][1:]])),
        "total_seconds": elapsed, "peak_memory_mb": mem,
        "checkpoint_sha256": file_sha256(out / "checkpoint.pt"),
        "cache_sha256": qe_io.sha256_file(cache),
    }
    (out / "endurance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "endurance.log").write_text(
        "\n".join(f"epoch={h['epoch']} seconds={h['seconds']:.3f} loss={h['train_loss']:.6f}"
                  for h in extra["history"]) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
