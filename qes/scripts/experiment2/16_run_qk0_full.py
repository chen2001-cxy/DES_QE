"""QK-I2: full QK-0 run chain. Default is dry-run; --run performs 512/256/128."""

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

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, per_context_regret  # noqa: E402
from qe.quantum.kernel import (  # noqa: E402
    NystromKRR, kernel_call_count, kernel_matrix, rbf_gamma,
)
from qe.quantum.qk0 import (  # noqa: E402
    build_index, kernel_diagnostics, load_index, save_index, select_lambda,
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        return float(s.PeakWorkingSetSize / (1024 * 1024))
    except Exception:
        return 0.0


def code_identity() -> dict:
    files = ("scripts/experiment2/16_run_qk0_full.py", "src/qe/quantum/kernel.py",
             "src/qe/quantum/qk0.py", "src/qe/quantum/experiment.py")
    return {f: sha(ROOT / f) for f in files}


def make_run_id(config_sha: str, cache_sha: str, index_sha: str, code: dict) -> str:
    raw = json.dumps({"config": config_sha, "cache": cache_sha, "index": index_sha,
                      "code": code}, sort_keys=True, separators=(",", ":")).encode()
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
    return {"cache": cfg["cache"], "index": str(index_path), "checks": checks,
            "kernels": cfg["kernels"], "lambdas": cfg["krr"]["lambdas"],
            "kernel_calls_per_quantum_kernel": kernel_call_count(512, 256, 128, 9)}


def compute_kernel_blocks(kind, X_train, X_val, X_land, X_ctx, empty_val, empty_ctx, gamma):
    """Compute every kernel block once; empty contexts are batched as 2-D input."""
    t0 = time.perf_counter()
    K_nm = kernel_matrix(X_train, X_land, kind, gamma)
    K_mm = kernel_matrix(X_land, X_land, kind, gamma)
    t_train = time.perf_counter() - t0
    t1 = time.perf_counter()
    K_val = kernel_matrix(X_val, X_land, kind, gamma)
    K_val0 = kernel_matrix(empty_val, X_land, kind, gamma)
    t_validation = time.perf_counter() - t1
    t2 = time.perf_counter()
    K_ctx = np.stack([kernel_matrix(X, X_land, kind, gamma) for X in X_ctx])
    K_ctx0 = kernel_matrix(np.stack(empty_ctx), X_land, kind, gamma)
    t_context = time.perf_counter() - t2
    blocks = {"K_nm": K_nm, "K_mm": K_mm, "K_val": K_val, "K_val0": K_val0,
              "K_ctx": K_ctx, "K_ctx0": K_ctx0}
    return blocks, {
        "train_landmark_seconds": t_train,
        "validation_seconds": t_validation,
        "context_seconds": t_context,
        "total_seconds": time.perf_counter() - t0,
        "nbytes": {k: int(v.nbytes) for k, v in blocks.items()},
        "nbytes_total": int(sum(v.nbytes for v in blocks.values())),
        "process_peak_mb_cumulative": peak_memory_mb(),
    }


def predict_contexts(model, K_ctx, K_ctx0):
    empty_pred = model.predict(K_ctx0)
    return np.stack([model.predict(K_ctx[i]) - empty_pred[i] for i in range(len(K_ctx))])


def validation_metrics(pred, labels, data):
    regrets = [per_context_regret(pred, labels, data.domains[k]["full"]) for k in (1, 2, 3)]
    return {"validation_regret": float(np.mean(regrets)),
            "validation_context_mae": float(np.mean(np.abs(pred - labels))),
            "validation_regret_by_k": {str(k): float(np.mean(r)) for k, r in zip((1, 2, 3), regrets)}}


def assess_gates(kernel_results: dict, cfg: dict) -> dict:
    gate = cfg["gate"]
    classical = [v["validation"]["validation_regret"] for k, v in kernel_results.items()
                 if not k.startswith("qk")]
    best = float(min(classical))
    result = {"best_classical_validation_regret": best, "quantum_kernels": {}}
    for kind in ("qk_a", "qk_b"):
        if kind not in kernel_results:
            continue
        e = kernel_results[kind]
        d = e["diagnostics"]
        reg = e["validation"]["validation_regret"]
        abs_floor = float(gate["absolute_tolerance"])
        if best < abs_floor:
            allowed = best + abs_floor
            rule = "absolute"
        else:
            allowed = best * (1.0 + float(gate["relative_tolerance"]))
            rule = "relative"
        checks = {
            "kernel_offdiag_std": d["mm_offdiag_std"] >= float(gate["min_offdiag_std"]),
            "kernel_effective_rank": d["effective_rank_95"] >= int(gate["min_effective_rank"]),
            "validation_regret": reg <= allowed,
            "time_budget": e["cost"]["context_seconds"] + e["cost"]["train_landmark_seconds"]
                          + e["cost"]["validation_seconds"] <= float(gate["max_seconds"]),
        }
        result["quantum_kernels"][kind] = {
            "allowed_validation_regret": allowed, "rule": rule,
            "observed_validation_regret": reg, "checks": checks,
            "pass": all(checks.values()),
        }
    result["pass"] = bool(any(v["pass"] for v in result["quantum_kernels"].values()))
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/qk0.yaml")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute the full fixed run")
    mode.add_argument("--dry-run", action="store_true", help="only print the plan (default)")
    mode.add_argument("--rebuild-index", action="store_true", help="rebuild the fixed index only")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    config_sha = qe_io.sha256_file_normalized(ROOT / args.config)
    cache_path = ROOT / cfg["cache"]
    index_path = ROOT / cfg["index"]
    cache_sha = sha(cache_path)
    if cache_sha != cfg["cache_sha256"]:
        raise SystemExit(f"cache sha256 mismatch: {cache_sha} != {cfg['cache_sha256']}")
    data = load_experiment_data(cache_path, holdout_seed=2026)
    cache = np.load(cache_path, allow_pickle=True)
    if args.rebuild_index:
        save_index(index_path, build_index(data, cache, seed=int(cfg["sample"]["seed"]),
                                           orders=tuple(cfg["sample"]["orders"])))
        print(json.dumps({"index": str(index_path), "sha256": sha(index_path)}, ensure_ascii=False, indent=2))
        return 0
    if not index_path.exists():
        raise SystemExit(f"index missing; run with --rebuild-index first: {index_path}")
    index = load_index(index_path)
    p = plan(cfg, index, index_path)
    index_sha = sha(index_path)
    code = code_identity()
    rid = make_run_id(config_sha, cache_sha, index_sha, code)
    out = ROOT / cfg["outputs"]["run_dir"] / rid
    p.update({"run_id": rid, "config_sha256": config_sha, "cache_sha256": cache_sha,
              "index_sha256": index_sha, "code_identity": code, "output_dir": str(out),
              "mode": "run" if args.run else "dry-run"})
    if not args.run:
        print(json.dumps(p, ensure_ascii=False, indent=2))
        return 0
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")

    tr_ctx, tr_sub = index["train_contexts"], index["train_subsets"]
    va_ctx, va_sub = index["validation_samples_contexts"], index["validation_samples_subsets"]
    lm_ctx, lm_sub = tr_ctx[index["landmarks"]], tr_sub[index["landmarks"]]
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
                            "command": " ".join(sys.argv), "rbf_gamma": float(gamma)},
              "kernels": {}, "rbf_gamma": float(gamma)}
    model_states = {}
    for kind in cfg["kernels"]:
        blocks, cost = compute_kernel_blocks(kind, X_train, X_val, X_land, X_ctx,
                                             empty_val, empty_ctx, gamma)
        diag = kernel_diagnostics(blocks["K_nm"], blocks["K_mm"], y_train, cfg["krr"]["eps"])
        rows, val_preds, ctx_preds, models = [], {}, {}, {}
        for lam in cfg["krr"]["lambdas"]:
            model = NystromKRR(lam=float(lam), eps=float(cfg["krr"]["eps"])).fit(
                blocks["K_nm"], blocks["K_mm"], y_train)
            val_pred = model.predict(blocks["K_val"]) - model.predict(blocks["K_val0"])
            ctx_pred = predict_contexts(model, blocks["K_ctx"], blocks["K_ctx0"])
            metrics = validation_metrics(ctx_pred, labels_ctx, data)
            val_mae = float(np.mean(np.abs(val_pred - y_val)))
            rows.append({"lambda": float(lam), **metrics, "validation_sample_mae": val_mae})
            models[float(lam)] = model
            val_preds[float(lam)] = val_pred
            ctx_preds[float(lam)] = ctx_pred
        selected = select_lambda(rows, [float(v) for v in cfg["krr"]["lambdas"]])
        lam = selected["lambda"]
        chosen = models[lam]
        model_states[f"{kind}_inv_sqrt"] = chosen.inv_sqrt
        model_states[f"{kind}_w"] = chosen.w
        model_states[f"{kind}_lambda"] = np.array(lam)
        result["kernels"][kind] = {
            "lambda_rows": rows, "selected_lambda": lam,
            "validation": {k: v for k, v in selected.items() if k != "lambda"},
            "diagnostics": diag, "cost": cost,
            "kernel_calls": int(kernel_call_count(512, 256, 128, 9)) if kind.startswith("qk") else 0,
            "predictions": ctx_preds[lam], "validation_predictions": val_preds[lam],
        }
    result["gate_assessment"] = assess_gates(result["kernels"], cfg)

    staging = out.parent / f".{rid}.staging"
    if staging.exists():
        raise SystemExit(f"staging already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        (staging / "config.yaml").write_text((ROOT / args.config).read_text(encoding="utf-8"), encoding="utf-8")
        (staging / "index.npz").write_bytes(index_path.read_bytes())
        np.savez_compressed(staging / "predictions.npz",
                            contexts=val_ctx, labels=labels_ctx,
                            kernels=np.asarray(cfg["kernels"]),
                            **{f"pred_{k}": result["kernels"][k]["predictions"] for k in cfg["kernels"]})
        np.savez_compressed(staging / "models.npz", **model_states,
                            kernels=np.asarray(cfg["kernels"]), rbf_gamma=np.array(gamma))
        for kind in result["kernels"]:
            result["kernels"][kind].pop("predictions", None)
            result["kernels"][kind].pop("validation_predictions", None)
        (staging / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (staging / "run_meta.json").write_text(json.dumps(result["run_meta"], ensure_ascii=False, indent=2), encoding="utf-8")
        required = ["config.yaml", "index.npz", "predictions.npz", "models.npz",
                    "summary.json", "run_meta.json"]
        missing = [f for f in required if not (staging / f).exists()]
        if missing:
            raise SystemExit(f"staging incomplete: {missing}")
        os.replace(staging, out)
    except Exception:
        if staging.exists():
            for pth in sorted(staging.rglob("*"), reverse=True):
                if pth.is_file():
                    pth.unlink()
                elif pth.is_dir():
                    pth.rmdir()
            staging.rmdir()
        raise
    print(json.dumps({"run_id": rid, "output": str(out)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
