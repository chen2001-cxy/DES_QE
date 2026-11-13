"""方案 C2 的收尾：仅重算二阶对照，并补逐日/配对汇总与溯源字段。

不重训神经模型；读取已有 `10_sets_c2_*.json`，用生产模块
（`qe.set_ridge` + `qe.sets_scaling`）重算二阶预测，更新 JSON。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from qe import io as qe_io  # noqa: E402
from qe.set_ridge import fit_ridge, predict, set_features  # noqa: E402


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=None)
    parser.add_argument("--results", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "configs/sets_c.yaml").read_text(encoding="utf-8"))
    cache_path = Path(args.cache) if args.cache else sorted((ROOT / "reports").glob("09_set_cache_full_*.npz"))[-1]
    res_path = Path(args.results) if args.results else sorted((ROOT / "reports").glob("10_sets_c2_*.json"))
    res_path = [p for p in res_path if "prefix" not in p.name][-1]
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    data = np.load(cache_path, allow_pickle=True)
    labels = data["labels"].astype(np.float64)
    losses = data["losses"].astype(np.float64)
    masks = data["masks"].astype(bool)
    z = data["z"].astype(np.float64)
    ctx = data["ctx"].astype(np.float64)

    mod = load_script("train10", "10_train_sets.py")
    tr, va, te = mod.split_by_day(ctx, cfg)
    z_mean = z[tr].mean(axis=(0, 1), keepdims=True)
    z_std = z[tr].std(axis=(0, 1), keepdims=True)
    z_std[z_std < 1e-8] = 1.0
    zs = (z - z_mean) / z_std

    Xtr = np.stack([set_features(zs[i], masks[i], ctx[i]) for i in np.where(tr)[0]])
    Xte = np.stack([set_features(zs[i], masks[i], ctx[i]) for i in np.where(te)[0]])
    model = fit_ridge(Xtr.reshape(-1, Xtr.shape[-1]), labels[tr].reshape(-1), alpha=1.0)
    pred = predict(Xte.reshape(-1, Xte.shape[-1]), model).reshape(len(np.where(te)[0]), -1)

    te_idx = np.where(te)[0]
    sizes = masks.sum(axis=2).astype(int)
    m = mod.metrics(labels[te_idx].ravel(), pred.ravel())
    m["per_k_mae"] = mod.per_k_mae(labels[te_idx], pred, sizes[te_idx])
    m["selection"] = {str(i): mod.selection_metrics(labels[i], losses[i], masks[i], pred[n])
                      for n, i in enumerate(te_idx)}
    m["seed"] = 0
    m["val_mae"] = None
    m["deterministic"] = True
    payload["models"]["ridge2"] = [dict(m, seed=s) for s in (0, 1, 2)]
    payload["ridge_model"] = {"alpha": model["alpha"], "scale": model["scale"].tolist(),
                              "w": model["w"].tolist(),
                              "features": "sum z, sum pair(z_i+z_j), sum pair|z_i-z_j|, ctx; 空集差分"}
    payload["split_days"] = {"train": [0, 5], "val": [6, 8], "eval": [9, 11]}
    payload["cache_identity"] = {
        "cache": cache_path.name, "cache_sha256": qe_io.sha256_file(cache_path),
        "split": payload.get("split"), "label_scale": payload.get("label_scale"),
    }
    payload["code_identity"]["set_ridge"] = qe_io.sha256_file(ROOT / "src/qe/set_ridge.py")
    payload["code_identity"]["sets_scaling"] = qe_io.sha256_file(ROOT / "src/qe/sets_scaling.py")

    # 逐日与配对汇总
    days = ctx[te_idx, 0].astype(int)
    summary = {}
    for name, runs in payload["models"].items():
        per_day = {}
        for d in sorted(set(days.tolist())):
            cells = [k for k, dd in enumerate(days) if dd == d]
            per_day[f"day{d}"] = {
                f"K={k}": float(np.mean([runs[0]["selection"][str(te_idx[c])][f"K={k}"]["regret"] for c in cells]))
                for k in (1, 2, 3)
            }
        summary[name] = {"per_day_regret": per_day}
    pairs = {}
    for other in ("additive", "ridge2"):
        diffs = {}
        for k in (1, 2, 3):
            ds = [payload["models"]["deepset"][0]["selection"][str(i)][f"K={k}"]["regret"] for i in te_idx]
            ot = [payload["models"][other][0]["selection"][str(i)][f"K={k}"]["regret"] for i in te_idx]
            diffs[f"K={k}"] = float(np.mean(np.array(ds) - np.array(ot)))
        pairs[f"deepset_minus_{other}"] = diffs
    payload["per_day"] = summary
    payload["paired_regret_diff"] = pairs
    payload["note"] = "ridge2 由 10b 用生产模块重算；神经模型沿用 10 的结果"

    res_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ridge2 MAE", round(m["mae"], 4), "| empty pred", round(float(predict(np.zeros((1, Xte.shape[-1])), model)[0]), 8))
    print(f"更新 {res_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
