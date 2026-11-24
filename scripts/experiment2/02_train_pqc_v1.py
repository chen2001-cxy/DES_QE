"""Train one PQC V1 run or run the 3-epoch resource check."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "src"))

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, make_run_id, save_combination_index  # noqa: E402
from qe.quantum.train import fit_ridge_model, train_neural  # noqa: E402


def peak_memory_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        return 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--init-scale", type=float, default=None)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--build-index-only", action="store_true")
    parser.add_argument("--resource-check", action="store_true")
    args = parser.parse_args(argv)

    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["cache"]
    if not cache_path.exists():
        raise FileNotFoundError(cache_path)
    data = load_experiment_data(cache_path, cfg["holdout"]["seed"], cfg["holdout"]["fraction"])
    cache_hash = qe_io.sha256_file(cache_path)
    config_hash = qe_io.sha256_file_normalized(cfg_path)

    index_path = ROOT / cfg["outputs"]["index_dir"] / f"combination_index_seed{cfg['holdout']['seed']}.npz"
    save_combination_index(index_path, data, cache_hash, int(cfg["holdout"]["seed"]))
    print(f"index: {index_path} holdout={int(data.holdout.sum())} seen={int(data.seen.sum())}")
    if args.build_index_only:
        return 0

    resource_cfg = cfg["training"]["resource_check"]
    if args.resource_check:
        model_id = resource_cfg["model"]
        seed = int(resource_cfg["seed"])
        epochs = int(resource_cfg["epochs"])
        lr = float(resource_cfg["lr"])
        init_scale = float(resource_cfg["init_scale"])
        batch = int(resource_cfg["batch_contexts"])
    else:
        model_id = args.model
        if model_id is None:
            raise SystemExit("--model is required for a normal run")
        seed = args.seed
        epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
        lr = args.lr if args.lr is not None else 1e-3
        init_scale = args.init_scale if args.init_scale is not None else 0.01
        batch = int(cfg["training"]["batch_contexts"])

    rid = make_run_id(model_id, config_hash, cache_hash, seed)
    run_dir = ROOT / cfg["outputs"]["run_dir"] / rid
    run_dir.mkdir(parents=True, exist_ok=False)
    before = peak_memory_mb()
    start = time.perf_counter()

    if model_id == "M5":
        model = fit_ridge_model(data, args.alpha)
        torch.save({"alpha": args.alpha, "model": model}, run_dir / "checkpoint.pt")
        extra = {"alpha": args.alpha}
    else:
        model, extra = train_neural(
            model_id, data, seed=seed, epochs=epochs, batch_contexts=batch,
            lr=lr, hidden=args.hidden, init_scale=init_scale,
            patience=int(cfg["training"]["early_stopping_patience"]),
            min_delta=float(cfg["training"]["early_stopping_min_delta"]),
        )
        torch.save(model.state_dict(), run_dir / "checkpoint.pt")

    elapsed = time.perf_counter() - start
    after = peak_memory_mb()
    meta = {
        "run_id": rid, "model": model_id, "seed": seed, "epochs": epochs, "lr": lr,
        "init_scale": init_scale, "hidden": args.hidden, "batch_contexts": batch,
        "config_sha256": config_hash, "cache_sha256": cache_hash,
        "index_sha256": qe_io.sha256_file(index_path),
        "elapsed_seconds": elapsed, "peak_memory_mb": max(after, before),
        **{k: v for k, v in extra.items() if k != "history"},
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.resource_check:
        history = extra.get("history", [])
        resource_report = {
            "run_id": rid, "model": model_id, "epochs": epochs,
            "epoch_seconds": [h["seconds"] for h in history],
            "total_seconds": elapsed, "peak_memory_mb": max(after, before),
            "full_grid_runs": 6 * 6 * 3,
            "full_epoch_budget": 6 * 6 * 3 * 150,
            "estimated_full_seconds": elapsed * (6 * 6 * 3 * 150) / max(epochs, 1),
        }
        (run_dir / "resource_check.json").write_text(json.dumps(resource_report, indent=2), encoding="utf-8")
        shutil_json = json.dumps(resource_report, indent=2)
        print(shutil_json)
    print(f"run: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
