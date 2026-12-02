"""Train one PQC V1 run or run the 3-epoch resource check."""

from __future__ import annotations

import argparse
import hashlib
import json
import importlib.metadata
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, make_run_id, save_combination_index  # noqa: E402
from qe.quantum.identity import candidate_hash  # noqa: E402
from qe.quantum.train import evaluate_predictions, fit_ridge_model, predict_ridge, predict_scores, train_neural  # noqa: E402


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


def sha256_hex(payload) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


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
    cache_hash = qe_io.sha256_file(cache_path)
    if cache_hash.lower() != cfg["cache_sha256"].lower():
        raise SystemExit(f"cache hash mismatch: {cache_hash} != {cfg['cache_sha256']}")
    data = load_experiment_data(cache_path, cfg["holdout"]["seed"], cfg["holdout"]["fraction"])
    config_hash = qe_io.sha256_file_normalized(cfg_path)

    index_path = ROOT / cfg["index"]["path"]
    if args.build_index_only:
        if index_path.exists():
            actual = qe_io.sha256_file(index_path)
            if actual.lower() != cfg["index"]["sha256"].lower():
                raise SystemExit(f"existing index hash mismatch: {actual}")
            print(f"index already frozen: {index_path}")
            return 0
        save_combination_index(index_path, data, cache_hash, int(cfg["holdout"]["seed"]))
        print(f"index written: {index_path}")
        return 0
    if not index_path.exists():
        raise SystemExit(f"frozen index missing: {index_path}")
    index_hash = qe_io.sha256_file(index_path)
    if index_hash.lower() != cfg["index"]["sha256"].lower():
        raise SystemExit(f"index hash mismatch: {index_hash} != {cfg['index']['sha256']}")
    print(f"index pinned: {index_path} holdout={int(data.holdout.sum())} seen={int(data.seen.sum())}")

    resource_cfg = cfg["training"]["resource_check"]
    if args.resource_check:
        model_id = args.model or resource_cfg["model"]
        if model_id == "M5":
            seed = None
            epochs = 0
            lr = 0.0
            init_scale = 0.0
        else:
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

    cand = candidate_hash(config_sha256=config_hash, cache_sha256=cache_hash,
                          index_sha256=index_hash, lr=lr, init_scale=init_scale,
                          hidden=args.hidden, alpha=args.alpha, epochs=epochs,
                          batch_contexts=batch)
    rid = make_run_id(model_id, cand, cache_hash, seed)
    base = ROOT / cfg["outputs"]["run_dir"]
    run_dir = (base / "resource_check" / rid) if args.resource_check else (base / rid)
    run_dir.mkdir(parents=True, exist_ok=False)
    before = peak_memory_mb()
    start = time.perf_counter()

    if model_id == "M5":
        model = fit_ridge_model(data, args.alpha)
        torch.save({"alpha": args.alpha, "model": model}, run_dir / "checkpoint.pt")
        extra = {"alpha": args.alpha, "history": []}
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
        "run_id": rid, "candidate_hash": cand, "model": model_id, "seed": seed,
        "epochs": epochs, "lr": lr, "init_scale": init_scale, "hidden": args.hidden,
        "alpha": args.alpha, "batch_contexts": batch,
        "config_sha256": config_hash, "cache_sha256": cache_hash, "index_sha256": index_hash,
        "checkpoint_sha256": qe_io.sha256_file(run_dir / "checkpoint.pt"),
        "git_commit": git_head(), "command": " ".join(sys.argv),
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "pennylane": importlib.metadata.version("pennylane"),
        "worktree_dirty": bool(subprocess.run(["git", "diff", "--quiet"], cwd=ROOT).returncode or
                                  subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode),
        "split": {"train": int(data.split.train.sum()), "val": int(data.split.val.sum()),
                  "eval": int(data.split.eval.sum())},
        "domains": {str(k): {w: int(len(v)) for w, v in data.domains[k].items()} for k in (1, 2, 3)},
        "label_scale": float(data.label_scale),
        "elapsed_seconds": elapsed, "peak_memory_mb": max(after, before),
        **{k: v for k, v in extra.items() if k != "history"},
    }
    val_idx = np.flatnonzero(data.split.val)
    if model_id == "M5":
        val_pred = predict_ridge(model, data, val_idx)
    else:
        val_pred = predict_scores(model_id, model, data, val_idx, np.arange(176))
    val_metrics = evaluate_predictions(data, val_pred, val_idx, scaled=True)
    val_metrics["mean_regret_seen"] = float(np.mean(list(val_metrics["regret_seen"].values())))
    val_metrics["mean_regret_full"] = float(np.mean(list(val_metrics["regret_full"].values())))
    val_raw = val_pred * data.label_scale
    seen_idx = np.flatnonzero(data.seen)
    val_metrics["mae_seen"] = float(np.mean(np.abs(val_raw[:, seen_idx] - data.labels[val_idx][:, seen_idx])))
    val_metrics["mae_full"] = float(np.mean(np.abs(val_raw - data.labels[val_idx])))
    (run_dir / "validation.json").write_text(json.dumps(val_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["validation"] = val_metrics
    history = extra.get("history", [])
    meta["epochs_ran"] = len(history) if model_id != "M5" else None
    meta["best_epoch"] = (min(history, key=lambda h: h["val_regret"])["epoch"] if history else None)
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.resource_check:
        history = extra.get("history", [])
        model_runs = 6 if model_id == "M5" else 18
        model_epoch_budget = 0 if model_id == "M5" else model_runs * 150
        if model_id == "M5":
            estimated = elapsed * 6
        else:
            stable = history[1:] if len(history) > 1 else history
            stable_seconds = sum(h["seconds"] for h in stable) / max(len(stable), 1)
            estimated = stable_seconds * model_epoch_budget
        resource_report = {
            "run_id": rid, "model": model_id, "epochs": epochs,
            "epoch_seconds": [h["seconds"] for h in history],
            "total_seconds": elapsed, "peak_memory_mb": max(after, before),
            "model_runs": model_runs, "model_epoch_budget": model_epoch_budget,
            "estimated_model_seconds": estimated,
            "estimated_model_hours": estimated / 3600.0,
        }
        (run_dir / "resource_check.json").write_text(json.dumps(resource_report, indent=2), encoding="utf-8")
        print(json.dumps(resource_report, indent=2))
    print(f"run: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
