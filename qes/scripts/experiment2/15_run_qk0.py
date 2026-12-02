"""Build the fixed QK-0 index or run the small five-kernel smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, per_context_regret  # noqa: E402
from qe.quantum.kernel import NystromKRR, kernel_call_count, kernel_matrix, rbf_gamma  # noqa: E402
from qe.quantum.qk0 import build_index, load_index, save_index  # noqa: E402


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


def run_kernel(kind, X_train, y_train, X_val, y_val, X_land, X_contexts, empty,
               empty_val, labels, data, contexts, gamma=None):
    t0 = time.perf_counter()
    K_nm = kernel_matrix(X_train, X_land, kind, gamma)
    K_mm = kernel_matrix(X_land, X_land, kind, gamma)
    fit = time.perf_counter()
    model = NystromKRR(lam=1.0).fit(K_nm, K_mm, y_train)
    K_val = kernel_matrix(X_val, X_land, kind, gamma)
    K_val0 = kernel_matrix(empty_val, X_land, kind, gamma)
    val_pred = model.predict(K_val) - model.predict(K_val0)
    val_mae = float(np.mean(np.abs(val_pred - y_val)))
    preds = []
    for i, X in enumerate(X_contexts):
        K = kernel_matrix(X, X_land, kind, gamma)
        K0 = kernel_matrix(empty[i:i + 1], X_land, kind, gamma)
        preds.append(model.predict(K) - model.predict(K0)[0])
    pred = np.stack(preds)
    end = time.perf_counter()
    labels_ctx = labels[contexts]
    mae = float(np.mean(np.abs(pred - labels_ctx)))
    reg = np.mean([np.mean(per_context_regret(pred, labels_ctx, data.domains[k]["full"]))
                   for k in (1, 2, 3)])
    eig = np.linalg.eigvalsh((K_mm + K_mm.T) / 2.0)
    pairs = kernel_call_count(len(X_train), len(X_val), len(X_land), len(X_contexts))
    return {
        "kernel": kind, "mae": mae, "mean_regret": float(reg),
        "validation_sample_mae": val_mae,
        "fit_seconds": fit - t0, "predict_seconds": end - fit, "total_seconds": end - t0,
        "kernel_rows": int(len(X_train)), "validation_samples": int(len(X_val)),
        "landmarks": int(len(X_land)), "kernel_pairs": int(pairs),
        "qnode_calls": int(pairs) if kind.startswith("qk") else 0,
        "logical_state_inputs": int(2 * pairs) if kind.startswith("qk") else 0,
        "diagnostic_qnode_calls": 64 if kind.startswith("qk") else 0,
        "kernel_mm_symmetric": bool(np.allclose(K_mm, K_mm.T)),
        "kernel_mm_diag": float(np.mean(np.diag(K_mm))),
        "kernel_mm_min_eig": float(eig.min()),
        "predictions": pred,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/qk0.yaml")
    parser.add_argument("--build-index-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["cache"]
    index_path = ROOT / cfg["index"]
    data = load_experiment_data(cache_path, holdout_seed=2026)
    cache = np.load(cache_path, allow_pickle=True)
    if args.build_index_only:
        idx = build_index(data, cache, seed=int(cfg["sample"]["seed"]), orders=tuple(cfg["sample"]["orders"]))
        save_index(index_path, idx)
        print(json.dumps({"index": str(index_path), "train": len(idx["train_contexts"]),
                          "validation": len(idx["validation_samples_contexts"]),
                          "validation_contexts": len(idx["validation_contexts"]),
                          "landmarks": len(idx["landmarks"])}, ensure_ascii=False, indent=2))
        return 0
    if not args.smoke:
        raise SystemExit("use --build-index-only or --smoke")
    if not index_path.exists():
        raise SystemExit("QK-0 index missing; run --build-index-only first")
    idx = load_index(index_path)
    index_hash = qe_io.sha256_file(index_path)
    config_hash = qe_io.sha256_file_normalized(ROOT / args.config)
    run_id = f"smoke_{config_hash[:8]}_{index_hash[:8]}"
    out = ROOT / cfg["outputs"]["run_dir"] / run_id
    out.mkdir(parents=True, exist_ok=True)

    # Smoke deliberately uses a subset of the frozen index; it does not touch evaluation.
    n_train, n_val, n_land = 32, 16, 8
    rng = np.random.default_rng(2026)
    tr = rng.choice(len(idx["train_contexts"]), size=n_train, replace=False)
    va = rng.choice(len(idx["validation_samples_contexts"]), size=n_val, replace=False)
    lm = rng.choice(n_train, size=n_land, replace=False)
    tr_ctx, tr_sub = idx["train_contexts"][tr], idx["train_subsets"][tr]
    va_ctx, va_sub = idx["validation_samples_contexts"][va], idx["validation_samples_subsets"][va]
    lm_idx = tr[lm]
    lm_ctx, lm_sub = idx["train_contexts"][lm_idx], idx["train_subsets"][lm_idx]
    contexts = idx["validation_contexts"][:3]
    X_train = data.qfeatures[tr_ctx, tr_sub]
    y_train = data.labels[tr_ctx, tr_sub]
    X_val = data.qfeatures[va_ctx, va_sub]
    y_val = data.labels[va_ctx, va_sub]
    X_land = data.qfeatures[lm_ctx, lm_sub]
    X_contexts = [data.qfeatures[c, np.arange(176)] for c in contexts]
    empty = np.stack([data.qempty[c] for c in contexts])
    empty_val = np.stack([data.qempty[c] for c in va_ctx])
    gamma = rbf_gamma(X_train)
    rows = []
    for kind in cfg["smoke"]["kernels"]:
        rows.append(run_kernel(kind, X_train, y_train, X_val, y_val, X_land, X_contexts,
                               empty, empty_val, data.labels, data, contexts, gamma))
    qk_a = next(r for r in rows if r["kernel"] == "qk_a")
    qk_b = next(r for r in rows if r["kernel"] == "qk_b")
    report = {
        "run_id": run_id, "config_sha256": config_hash, "index_sha256": index_hash,
        "cache_sha256": qe_io.sha256_file(cache_path),
        "n_train": n_train, "n_validation": n_val, "n_landmarks": n_land,
        "rbf_gamma": float(gamma),
        "validation_contexts": [int(c) for c in contexts],
        "kernels": [{k: v for k, v in r.items() if k != "predictions"} for r in rows],
        "qk_ab_max_abs_diff": float(np.max(np.abs(
            np.stack([r for r in rows if r["kernel"] == "qk_a"][0]["predictions"])
            - np.stack([r for r in rows if r["kernel"] == "qk_b"][0]["predictions"])))),
        "peak_memory_mb": peak_memory_mb(),
        "smoke_only": True,
    }
    # Recompute A/B kernel difference on the same landmark set, not on predictions.
    K_a = kernel_matrix(X_land, X_land, "qk_a")
    K_b = kernel_matrix(X_land, X_land, "qk_b")
    report["qk_ab_kernel_matrix_max_abs_diff"] = float(np.max(np.abs(K_a - K_b)))
    full_pairs = kernel_call_count(512, 256, 128, 9)
    smoke_pairs = next(r["kernel_pairs"] for r in rows if r["kernel"] == "qk_a")
    report["diagnostic_qnode_calls_per_arm"] = 64
    report["diagnostic_qnode_calls_total"] = 128
    report["extrapolated_full_qk0_seconds"] = {
        r["kernel"]: float(r["total_seconds"] * full_pairs / smoke_pairs)
        for r in rows if r["kernel"].startswith("qk")
    }
    (out / "smoke.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "smoke.log").write_text("\n".join(
        f"{r['kernel']} mae={r['mae']:.6f} regret={r['mean_regret']:.6f} seconds={r['total_seconds']:.3f}"
        for r in rows) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
