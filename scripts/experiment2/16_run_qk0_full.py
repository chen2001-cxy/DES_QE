"""QK-I2: full QK-0 run chain. Default is dry-run; --run performs the fixed 512/256/128 run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, per_context_regret  # noqa: E402
from qe.quantum.kernel import (  # noqa: E402
    NystromKRR, kernel_call_count, kernel_matrix, rbf_gamma,
)
from qe.quantum.qk0 import (  # noqa: E402
    build_index, kernel_diagnostics, load_index, save_index, select_lambda,
)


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
        s = PMC(); s.cb = ctypes.sizeof(PMC)
        k = ctypes.WinDLL("kernel32"); p = ctypes.WinDLL("psapi")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(s), s.cb)
        return s.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        return 0.0


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_identity() -> dict:
    files = ("scripts/experiment2/16_run_qk0_full.py", "src/qe/quantum/kernel.py",
             "src/qe/quantum/qk0.py", "src/qe/quantum/experiment.py")
    return {f: sha(ROOT / f) for f in files}


def run_id(config_sha: str, index_sha: str) -> str:
    raw = f"{config_sha}:{index_sha}".encode()
    return "full_" + hashlib.sha256(raw).hexdigest()[:16]


def plan(cfg: dict, index: dict, index_path: Path) -> dict:
    checks = {
        "train": len(index["train_contexts"]),
        "validation": len(index["validation_samples_contexts"]),
        "landmarks": len(index["landmarks"]),
        "validation_contexts": len(index["validation_contexts"]),
        "evaluation_contexts": len(index["evaluation_contexts"]),
        "orders": [int(x) for x in index["orders"]],
    }
    expected = {"train": 512, "validation": 256, "landmarks": 128,
                "validation_contexts": 9, "evaluation_contexts": 0, "orders": [1, 2, 3]}
    if checks != expected:
        raise SystemExit(f"index counts mismatch: {checks} != {expected}")
    return {
        "cache": cfg["cache"],
        "index": str(index_path),
        "checks": checks,
        "kernels": cfg["kernels"],
        "lambdas": cfg["krr"]["lambdas"],
        "kernel_calls_per_quantum_kernel": kernel_call_count(512, 256, 128, 9),
        "output_dir": str(ROOT / cfg["outputs"]["run_dir"] / "qk0_full"),
    }


def compute_kernel_blocks(kind: str, X_train, X_val, X_land, X_ctx,
                          empty_val, empty_ctx, gamma):
    t0 = time.perf_counter()
    K_nm = kernel_matrix(X_train, X_land, kind, gamma)
    K_mm = kernel_matrix(X_land, X_land, kind, gamma)
    K_val = kernel_matrix(X_val, X_land, kind, gamma)
    K_val0 = kernel_matrix(empty_val, X_land, kind, gamma)
    K_ctx = np.stack([kernel_matrix(X, X_land, kind, gamma) for X in X_ctx])
    K_ctx0 = np.stack([kernel_matrix(e, X_land, kind, gamma) for e in empty_ctx])
    return {"K_nm": K_nm, "K_mm": K_mm, "K_val": K_val, "K_val0": K_val0,
            "K_ctx": K_ctx, "K_ctx0": K_ctx0,
            "kernel_seconds": time.perf_counter() - t0}


def predict_contexts(model, K_ctx, K_ctx0):
    return np.stack([model.predict(K_ctx[i]) - model.predict(K_ctx0[i])[0]
                     for i in range(len(K_ctx))])


def validation_metrics(pred: np.ndarray, labels: np.ndarray, data, contexts: np.ndarray) -> dict:
    regrets = [per_context_regret(pred, labels, data.domains[k]["full"]) for k in (1, 2, 3)]
    per_k = {str(k): float(np.mean(r)) for k, r in zip((1, 2, 3), regrets)}
    return {"validation_regret": float(np.mean(regrets)),
            "validation_context_mae": float(np.mean(np.abs(pred - labels))),
            "validation_regret_by_k": per_k}


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/qk0.yaml")
    ap.add_argument("--run", action="store_true", help="execute the full fixed run")
    ap.add_argument("--dry-run", action="store_true", help="only validate and print the plan")
    ap.add_argument("--rebuild-index", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["cache"]
    index_path = ROOT / cfg["index"]
    data = load_experiment_data(cache_path, holdout_seed=2026)
    cache = np.load(cache_path, allow_pickle=True)
    if args.rebuild_index:
        save_index(index_path, build_index(data, cache, seed=int(cfg["sample"]["seed"]),
                                           orders=tuple(cfg["sample"]["orders"])))
    if not index_path.exists():
        raise SystemExit(f"index missing; run with --rebuild-index first: {index_path}")
    index = load_index(index_path)
    p = plan(cfg, index, index_path)
    config_sha = qe_io.sha256_file_normalized(ROOT / args.config)
    index_sha = sha(index_path)
    rid = run_id(config_sha, index_sha)
    out = ROOT / cfg["outputs"]["run_dir"] / rid
    p["run_id"] = rid
    p["config_sha256"] = config_sha
    p["index_sha256"] = index_sha
    p["cache_sha256"] = sha(cache_path)
    p["output_dir"] = str(out)
    p["code_identity"] = code_identity()
    p["mode"] = "run" if args.run else "dry-run"
    if not args.run:
        print(json.dumps(p, ensure_ascii=False, indent=2))
        return 0
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")

    tr_ctx, tr_sub = index["train_contexts"], index["train_subsets"]
    va_ctx, va_sub = index["validation_samples_contexts"], index["validation_samples_subsets"]
    lm_idx = index["landmarks"]
    lm_ctx, lm_sub = tr_ctx[lm_idx], tr_sub[lm_idx]
    val_ctx = index["validation_contexts"]
    X_train = data.qfeatures[tr_ctx, tr_sub]
    y_train = data.labels[tr_ctx, tr_sub]
    X_val = data.qfeatures[va_ctx, va_sub]
    y_val = data.labels[va_ctx, va_sub]
    empty_val = np.stack([data.qempty[c] for c in va_ctx])
    X_land = data.qfeatures[lm_ctx, lm_sub]
    X_ctx = [data.qfeatures[c, np.arange(176)] for c in val_ctx]
    empty_ctx = [data.qempty[c] for c in val_ctx]
    labels_ctx = data.labels[val_ctx]
    gamma = rbf_gamma(X_train)

    result = {"run_meta": {**p, "generated_at": datetime.now().isoformat(timespec="seconds"),
                            "host": platform.node(), "python": sys.version,
                            "command": " ".join(sys.argv)},
              "kernels": {}, "config": cfg, "rbf_gamma": float(gamma)}
    for kind in cfg["kernels"]:
        blocks = compute_kernel_blocks(kind, X_train, X_val, X_land,
                                       X_ctx, empty_val, empty_ctx, gamma)
        diag = kernel_diagnostics(blocks["K_nm"], blocks["K_mm"], y_train, cfg["krr"]["eps"])
        rows = []
        val_pred_by_lam = {}
        ctx_pred_by_lam = {}
        for lam in cfg["krr"]["lambdas"]:
            model = NystromKRR(lam=float(lam), eps=float(cfg["krr"]["eps"])).fit(
                blocks["K_nm"], blocks["K_mm"], y_train)
            val_pred = model.predict(blocks["K_val"]) - model.predict(blocks["K_val0"])
            ctx_pred = predict_contexts(model, blocks["K_ctx"], blocks["K_ctx0"])
            metrics = validation_metrics(ctx_pred, labels_ctx, data, val_ctx)
            val_mae = float(np.mean(np.abs(val_pred - y_val)))
            rows.append({"lambda": float(lam), **metrics, "validation_sample_mae": val_mae})
            val_pred_by_lam[float(lam)] = val_pred
            ctx_pred_by_lam[float(lam)] = ctx_pred
        selected = select_lambda(rows, [float(v) for v in cfg["krr"]["lambdas"]])
        lam = selected["lambda"]
        result["kernels"][kind] = {
            "lambda_rows": rows, "selected_lambda": lam,
            "validation": {k: v for k, v in selected.items() if k != "lambda"},
            "diagnostics": diag,
            "kernel_seconds": blocks["kernel_seconds"],
            "kernel_calls": int(kernel_call_count(512, 256, 128, 9)) if kind.startswith("qk") else 0,
            "cost": {"kernel_seconds": blocks["kernel_seconds"], "peak_memory_mb": peak_memory_mb()},
            "predictions": ctx_pred_by_lam[lam], "validation_predictions": val_pred_by_lam[lam],
        }
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text((ROOT / args.config).read_text(encoding="utf-8"), encoding="utf-8")
    (out / "index.npz").write_bytes(index_path.read_bytes())
    np.savez_compressed(out / "predictions.npz", contexts=val_ctx, labels=labels_ctx,
                        kernels=np.asarray(cfg["kernels"]),
                        **{f"pred_{k}": result["kernels"][k]["predictions"] for k in cfg["kernels"]})
    for kind in result["kernels"]:
        result["kernels"][kind].pop("predictions", None)
        result["kernels"][kind].pop("validation_predictions", None)
    atomic_json(out / "summary.json", result)
    atomic_json(out / "run_meta.json", result["run_meta"])
    print(json.dumps({"run_id": rid, "output": str(out)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
