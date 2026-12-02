"""方案 C2 收尾：仅重算二阶，并补三种子平均的逐日/配对汇总与重算身份。

不重训神经模型。读取已有 `10_sets_c2_*.json`，用当前模块重算二阶预测：
- 默认取最新一份结果并打印路径；显式 `--input` 时以参数为准；
- 校验输入缓存哈希与父结果记录一致；
- 覆盖已有结果必须 `--force`，并记录父结果哈希与本次重算身份。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from qe import io as qe_io  # noqa: E402
from qe.set_ridge import fit_ridge, predict, set_features  # noqa: E402


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "experiment1" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="10 的结果 JSON")
    parser.add_argument("--cache", default=None, help="09 的 npz；默认取父结果记录")
    parser.add_argument("--dataset", default=None, help="期望的数据集标签，用于校验父结果")
    parser.add_argument("--sets-config", default=None)
    parser.add_argument("--out", default=None, help="输出路径；默认覆盖 --input")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.input:
        res_path = Path(args.input)
    else:
        res_path = sorted((ROOT / "reports").glob("10_*sets_c2_*.json"))
        res_path = [p for p in res_path if "prefix" not in p.name][-1]
    if not res_path.is_file():
        print(f"找不到结果文件 {res_path}", file=sys.stderr)
        return 1
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    payload["identity"] = dict(
        payload.get("identity", {}),
        recompute_script=qe_io.sha256_file(Path(__file__)),
    )
    if args.dataset and payload.get("dataset", "metr-la") != args.dataset:
        print(f"父结果数据集为 {payload.get('dataset')}，与 --dataset {args.dataset} 不一致", file=sys.stderr)
        return 1
    if args.sets_config and payload.get("sets_config") and \
            payload["sets_config"] != qe_io.sha256_file_normalized(ROOT / args.sets_config):
        print("父结果的 sets 配置与 --sets-config 不一致", file=sys.stderr)
        return 1

    cache_path = Path(args.cache) if args.cache else ROOT / "reports" / payload["cache"]
    if not cache_path.is_file():
        print(f"找不到缓存 {cache_path}", file=sys.stderr)
        return 1
    if qe_io.sha256_file(cache_path) != payload.get("cache_sha256"):
        print("缓存哈希与父结果记录不一致，拒绝拼接", file=sys.stderr)
        return 1

    dst = Path(args.out) if args.out else res_path
    if dst.exists() and not args.force:
        print(f"{dst.name} 已存在；覆盖需显式 --force（建议用 --out 另存）", file=sys.stderr)
        return 1

    cfg = yaml.safe_load((ROOT / (args.sets_config or "configs/sets_c.yaml")).read_text(encoding="utf-8"))
    data = np.load(cache_path, allow_pickle=True)
    labels = data["labels"].astype(np.float64)
    losses = data["losses"].astype(np.float64)
    masks = data["masks"].astype(bool)
    z = data["z"].astype(np.float64)
    ctx = data["ctx"].astype(np.float64)

    mod = load_script("train10", "10_train_sets.py")
    tr, va, te = mod.split_by_day(ctx, cfg)
    actual_split = {"train": int(tr.sum()), "val": int(va.sum()), "eval": int(te.sum())}
    recorded = payload.get("split")
    if recorded is not None and recorded != actual_split:
        print(f"父结果划分 {recorded} 与当前配置 {actual_split} 不一致，拒绝重算", file=sys.stderr)
        return 1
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
    m["deterministic"] = True
    payload["models"]["ridge2"] = [dict(m, seed=s) for s in (0, 1, 2)]
    payload["ridge_model"] = {"alpha": model["alpha"], "scale": model["scale"].tolist(),
                              "w": model["w"].tolist(),
                              "features": "sum z, sum pair, sum |diff|, ctx; 空集差分"}

    # 三种子平均的逐日与配对汇总
    days = ctx[te_idx, 0].astype(int)
    per_day = {}
    for name, runs in payload["models"].items():
        per_day[name] = {}
        for d in sorted(set(days.tolist())):
            cells = [k for k, dd in enumerate(days) if dd == d]
            per_day[name][f"day{int(d) + 1}"] = {
                f"K={k}": float(np.mean([
                    np.mean([r["selection"][str(te_idx[c])][f"K={k}"]["regret"] for c in cells])
                    for r in runs
                ]))
                for k in (1, 2, 3)
            }
    pairs = {}
    ds_by_seed = {r["seed"]: r for r in payload["models"]["deepset"]}
    for other in ("additive", "ridge2"):
        ot_by_seed = {r["seed"]: r for r in payload["models"][other]}
        pairs[f"deepset_minus_{other}"] = {}
        for k in (1, 2, 3):
            per_run = []
            for seed in sorted(set(ds_by_seed) & set(ot_by_seed)):
                r_ds, r_ot = ds_by_seed[seed], ot_by_seed[seed]
                ds = [r_ds["selection"][str(i)][f"K={k}"]["regret"] for i in te_idx]
                ot = [r_ot["selection"][str(i)][f"K={k}"]["regret"] for i in te_idx]
                per_run.append(float(np.mean(np.array(ds) - np.array(ot))))
            pairs[f"deepset_minus_{other}"][f"K={k}"] = {
                "mean": float(np.mean(per_run)), "per_seed": per_run,
            }
    payload["per_day"] = per_day
    payload["paired_regret_diff"] = pairs

    # 逐日 × 逐种子的遗憾，以及逐日配对差（用于种子稳定性）
    per_day_seed = {}
    for name, runs in payload["models"].items():
        per_day_seed[name] = {}
        for d in sorted(set(days.tolist())):
            cells = [c for c, dd in enumerate(days) if dd == d]
            per_day_seed[name][f"day{int(d) + 1}"] = {
                f"K={k}": [
                    float(np.mean([r["selection"][str(te_idx[c])][f"K={k}"]["regret"] for c in cells]))
                    for r in runs
                ]
                for k in (1, 2, 3)
            }
    day_pairs = {}
    for other in ("additive", "ridge2"):
        base = {r["seed"]: r for r in payload["models"]["deepset"]}
        cmp_ = {r["seed"]: r for r in payload["models"][other]}
        day_pairs[f"deepset_minus_{other}"] = {}
        for day in per_day_seed["deepset"]:
            day_pairs[f"deepset_minus_{other}"][day] = {}
            for k in (1, 2, 3):
                diffs = []
                for seed in sorted(set(base) & set(cmp_)):
                    per_run = per_day_seed["deepset"][day][f"K={k}"][
                        sorted(base).index(seed)
                    ] - per_day_seed[other][day][f"K={k}"][sorted(cmp_).index(seed)]
                    diffs.append(float(per_run))
                day_pairs[f"deepset_minus_{other}"][day][f"K={k}"] = {
                    "mean": float(np.mean(diffs)), "per_seed": diffs,
                }
    payload["per_day_regret_by_seed"] = per_day_seed
    payload["per_day_paired_regret"] = day_pairs
    payload["day_index_to_date"] = {str(i): str(d) for i, d in enumerate(data["dates"])}
    payload["evaluation_dates"] = [str(data["dates"][-1])]
    payload["day_index_note"] = "day 编号为缓存上下文中的零基日期索引；day_index_to_date 给出实际日期，evaluation_dates 为评价日"

    parent_sha = qe_io.sha256_file(res_path)
    payload["revision"] = {
        "parent_result_sha256": parent_sha,
        "recompute_script_sha256": qe_io.sha256_file(Path(__file__)),
        "recomputed": ["models.ridge2", "ridge_model", "per_day", "paired_regret_diff",
                       "per_day_regret_by_seed", "per_day_paired_regret"],
        "inherited": ["models.deepset", "models.additive", "weights", "label_scale"],
        "effective": {"alpha": model["alpha"], "features": "differenced set features",
                      "scaling": "X/x_std, no centering", "label_rule": "divide by train std only"},
        "note": "sets_scaling 未参与旧神经模型的原始训练，属当前实现",
    }
    payload["code_identity"]["set_ridge"] = qe_io.sha256_file(ROOT / "src/qe/set_ridge.py")
    payload["code_identity"]["recompute_script"] = qe_io.sha256_file(Path(__file__))

    if args.out:
        payload.pop("weights", None)  # 另存件不需要 Deep Sets 权重（11 读原 10 结果）
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    empty = float(predict(np.zeros((1, Xte.shape[-1])), model)[0])
    print(f"ridge2 MAE {m['mae']:.4f} | empty pred {empty:.1e} | paired "
          f"{ {k: round(v['K=1']['mean'],5) for k, v in pairs.items()} }")
    print(f"写入 {dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
