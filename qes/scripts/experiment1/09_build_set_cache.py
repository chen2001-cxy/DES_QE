"""方案 C：构建共享历史下的"集合效用 + 特征"缓存。

每个上下文 = (池, 时刻 t)：所有候选集合共享同一段历史，只在 t 分叉：
    U_t(S|H_t) = L_t(∅|H_t) - L_t(S|H_t)
监督标签与特征都只由 H_t（t 之前的观测）决定，当步真值只用于生成标签。

产物：reports/09_set_cache_<tag>.npz（float64），包含
    labels (N,176)  masks (N,176,10)  z (N,10,F)  context (N,16)  losses
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from qe import io as qe_io  # noqa: E402
from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.metrics import denormalize, fixed_domain_task_mae  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, climatology_series  # noqa: E402
from qe import registry  # noqa: E402
from qe.select import budget_size, train_variability  # noqa: E402
from qe.splits import select_first_complete_dates  # noqa: E402

FEATURES = [
    "last_value", "age", "ever_observed", "climatology",
    "train_mean", "train_std", "variability",
    "degree", "isolated", "neighbor_degree",
    "time_sin", "time_cos", "is_weekend",
    "pool_last_mean", "pool_age_mean", "pool_var_mean",
]
CONTEXT = ["day", "slot", "step", "timestamp", "pool_id"]


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "experiment1" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def node_features(ds, model, values, valid, history, t, last, age, h, pool, stats):
    """返回 (10, F) 的节点特征；只使用 t 之前的历史。"""
    n = ds.n_nodes
    degree = ds.adj.sum(axis=1)
    neigh_deg = ds.adj @ degree / np.maximum(ds.adj.sum(axis=1), 1)
    stamp = ds.timestamps[ds.split.val][t]
    hour = getattr(stamp, "hour", 0) + getattr(stamp, "minute", 0) / 60.0
    feats = np.zeros((len(pool), len(FEATURES)), dtype=np.float64)
    for r, node in enumerate(pool):
        ever = 1.0 if age[node] < 1000 else 0.0
        feats[r] = [
            last[node], age[node], ever, float(h[node]),
            stats["mean"][node], stats["std"][node], stats["var"][node],
            degree[node], float(degree[node] == 0), neigh_deg[node],
            np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
            1.0 if stamp.weekday() >= 5 else 0.0,
            float(np.mean(last[pool])), float(np.mean(age[pool])), float(np.mean(stats["var"][pool])),
        ]
    return feats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--experiment", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--sets-config", default="configs/sets_c.yaml")
    args = parser.parse_args(argv)

    exp_path = ROOT / args.experiment
    sets_path = ROOT / args.sets_config
    exp = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(sets_path.read_text(encoding="utf-8"))
    size = int(cfg["pool_size"])
    dataset_tag = str(exp["dataset"]).replace("-", "")

    fit_dir = ROOT / exp["output_root"] / "recon_fit"
    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    ok, message = registry.verify_config_hash(params.get("config_sha256"), exp_path)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    ok, message, data_fp = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / exp["processed_dir"]
    )
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr)
        return 1
    allowed = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    recon_cfg = ReconConfig(**{k: v for k, v in params["chosen"].items() if k in allowed})
    ds = load_dataset(exp["dataset"], root=ROOT, processed_dir=str(ROOT / exp["processed_dir"]))
    model = LaplacianReconstructor(ds.laplacian_norm, recon_cfg)

    values = ds.values[ds.split.val].astype(np.float64)
    valid = ds.valid_mask[ds.split.val]
    raw = ds.values_raw[ds.split.val]
    clim = climatology_series(np.load(fit_dir / "climatology.npy"), ds.timestamps[ds.split.val])
    init = last_valid_before(ds, ds.split.val.start)

    train_raw = ds.values_raw[ds.split.train]
    train_valid = ds.valid_mask[ds.split.train]
    stats = {
        "mean": np.nanmean(np.where(train_valid, train_raw, np.nan), axis=0),
        "std": np.nanstd(np.where(train_valid, train_raw, np.nan), axis=0),
        "var": train_variability(ds.values, ds.valid_mask, ds.split_range("train")),
    }

    mod05 = load_script("combo05", "05_combination_utility.py")
    excluded = set(cfg.get("exclude_nodes", []))
    seeds = [int(s) for s in cfg["pool_seeds"]]
    # 每类池各取一个（种子列表的第一个），共 3 个池
    pools_all = mod05.build_pools(ds, stats["var"], size, excluded, seeds[:1])
    if args.smoke:
        pools_all = dict(list(pools_all.items())[:1])

    history_k = int(cfg["history_k"])
    expected_k = budget_size(0.1, ds.n_nodes)
    if history_k != expected_k:
        print(
            f"history_k={history_k} 与 10% 预算不一致（应为 {expected_k}）；拒绝运行",
            file=sys.stderr,
        )
        return 1
    rng = np.random.default_rng(int(cfg["history_seed"]))
    history = np.zeros(ds.n_nodes, dtype=bool)
    history[rng.choice(ds.n_nodes, size=history_k, replace=False)] = True

    days = int(cfg["days"])
    per_day = int(cfg["timesteps_per_day"])
    val_ts = ds.timestamps[ds.split.val]
    selected = select_first_complete_dates(val_ts, days)
    if "require_dates" in cfg:
        first_req, last_req = [str(x) for x in cfg["require_dates"]]
        first_actual, last_actual = str(selected[0][0]), str(selected[-1][0])
        if (first_actual, last_actual) != (first_req, last_req):
            print(
                f"日期检查失败：要求 {first_req}..{last_req}，实际 {first_actual}..{last_actual}",
                file=sys.stderr,
            )
            return 1
    contexts = []
    for pool_name, pool in pools_all.items():
        for d, (date, start, stop) in enumerate(selected):
            slots = start + np.linspace(0, stop - start - 1, per_day).astype(int)
            for slot in slots:
                contexts.append((pool_name, pool, d, int(slot - start), int(slot)))
    if args.smoke:
        contexts = contexts[:2]

    subsets = [()]
    for order in range(1, int(cfg["max_order"]) + 1):
        subsets.extend(itertools.combinations(range(size), order))
    n_sets = len(subsets)

    labels = np.zeros((len(contexts), n_sets), dtype=np.float64)
    masks = np.zeros((len(contexts), n_sets, size), dtype=bool)
    losses = np.zeros((len(contexts), n_sets), dtype=np.float64)
    z_all = np.zeros((len(contexts), size, len(FEATURES)), dtype=np.float64)
    ctx_rows = np.zeros((len(contexts), len(CONTEXT)), dtype=np.float64)
    context_meta = []
    t0 = time.time()

    for ci, (pool_name, pool, day, slot, t) in enumerate(contexts):
        observed = np.zeros_like(valid)
        observed[:t] = history & valid[:t]
        last, age, h = model.state_at(values, valid, observed, climatology=clim, initial_last=init, t=t)
        z_all[ci] = node_features(ds, model, values, valid, history, t, last, age, h, pool, stats)
        ctx_rows[ci, :4] = [day, slot, t, float(ds.timestamps[ds.split.val][t].timestamp())]
        ctx_rows[ci, 4] = list(pools_all).index(pool_name)
        context_meta.append({"pool": pool_name, "day": day, "slot": slot, "step": t,
                             "timestamp": str(ds.timestamps[ds.split.val][t])})
        for si, subset in enumerate(subsets):
            mask = np.zeros(ds.n_nodes, dtype=bool)
            mask[[pool[i] for i in subset]] = True
            m = mask & valid[t]
            x = model._solve(m, values[t], h)
            loss = fixed_domain_task_mae(denormalize(x, ds.scaler), raw[t], np.ones(ds.n_nodes, dtype=bool), m)
            losses[ci, si] = loss if loss is not None else np.nan
            masks[ci, si] = mask[pool]
        labels[ci] = losses[ci, 0] - losses[ci]

    # 整步无有效真值的上下文不进入缓存（与 08 一致）；逐条记录剔除原因
    keep = ~np.isnan(losses).any(axis=1)
    dropped = [
        {
            "pool": str(contexts[i][0]),
            "day": int(contexts[i][2]),
            "slot": int(contexts[i][3]),
            "step": int(contexts[i][4]),
            "timestamp": str(ds.timestamps[ds.split.val][contexts[i][4]]),
            "valid_cells": int(valid[contexts[i][4]].sum()),
            "reason": "no valid truth at step",
        }
        for i in np.flatnonzero(~keep)
    ]
    if not keep.all():
        print(f"丢弃 {int((~keep).sum())} 个无有效真值的上下文")
        labels, masks, losses = labels[keep], masks[keep], losses[keep]
        z_all, ctx_rows = z_all[keep], ctx_rows[keep]
        context_meta = [m for m, k in zip(context_meta, keep) if k]
        contexts = [c for c, k in zip(contexts, keep) if k]

    tag = ("smoke" if args.smoke else "full")
    dst = ROOT / "reports" / (
        f"09_set_cache_{dataset_tag}_{tag}_"
        f"{qe_io.sha256_file_normalized(sets_path)[:8]}_"
        f"{qe_io.sha256_file(fit_dir / 'params.json')[:8]}.npz"
    )
    if dst.exists() and not args.force:
        print(f"已存在 {dst.name}；加 --force 覆盖", file=sys.stderr)
        return 1
    np.savez_compressed(
        dst,
        labels=labels, losses=losses, masks=masks, z=z_all, ctx=ctx_rows,
        subsets=np.array([list(s) for s in subsets], dtype=object),
        pool_nodes=np.array([pools_all[k] for k in pools_all], dtype=object),
        pool_names=np.array(list(pools_all)),
        node_ids=np.array(ds.node_ids, dtype=str),
        features=np.array(FEATURES),
        history_nodes=np.array(ds.node_ids, dtype=str)[history],
        timestamps=np.array([str(ds.timestamps[ds.split.val][t]) for _, _, _, _, t in contexts]),
        dataset=np.array(dataset_tag),
        dates=np.array([str(d) for d, _, _ in selected]),
        dropped_contexts=json.dumps(dropped, ensure_ascii=False),
        identity=json.dumps({
            "experiment_config": qe_io.sha256_file_normalized(exp_path),
            "sets_config": qe_io.sha256_file_normalized(sets_path),
            "params_sha256": qe_io.sha256_file(fit_dir / "params.json"),
            "data": data_fp,
            "script": qe_io.sha256_file(Path(__file__)),
            "history_seed": int(cfg["history_seed"]),
            "history_k": history_k,
        }, ensure_ascii=False),
    )
    print(f"contexts={len(contexts)} subsets={n_sets} labels={labels.shape} "
          f"({labels.nbytes/1e6:.2f} MB)  {round(time.time()-t0,1)} s")
    print(f"写入 {dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
