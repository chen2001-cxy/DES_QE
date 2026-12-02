"""局部组合效用（第一阶段初步证据版，因果协议）。

修正自 GPT 17 §4.2：
- 三类池定义一致（打散池都按"与已选节点不相邻"）；仅种子/起点不同；
- 运行前校验配置哈希与数据指纹；
- 覆盖保护提前到计算之前；
- 记录实际 step、时间戳、自然日与折分；
- Ridge 不惩罚截距；
- 池种子、Bootstrap 次数、折数、效应阈值来自配置。

本阶段只报告"初步证据"，不做结论冻结。

阅读提示
--------
输入数据 + params.json → 输出 reports/05_combination_utility_*.json。
每个集合都走 recon.trajectory（因果状态），再算固定分母任务效用；
--smoke 用 1 池 × 56 个 ≤2 阶集合验证链路，全量 9 池 × 176 个 ≤3 阶集合。
"""

from __future__ import annotations

import argparse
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
from qe import registry  # noqa: E402
from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.metrics import denormalize, fixed_domain_mae, fixed_domain_task_mae  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, climatology_series  # noqa: E402
from qe.select import train_variability  # noqa: E402


def subsets_of(size: int, order: int):
    out = [()]
    for k in range(1, order + 1):
        out.extend(itertools.combinations(range(size), k))
    return out


def build_pools(ds, variability, size, excluded, seeds):
    allowed = [i for i, n in enumerate(ds.node_ids) if n not in excluded]
    ranked = sorted(allowed, key=lambda i: -variability[i])
    nbr = {i: [j for j in np.flatnonzero(ds.adj[i] > 0) if j != i and ds.node_ids[j] not in excluded] for i in allowed}

    def bfs(start):
        pool, frontier = [start], [start]
        while len(pool) < size and frontier:
            node = frontier.pop(0)
            for nxt in sorted(nbr[node], key=lambda j: -variability[j]):
                if nxt not in pool:
                    pool.append(nxt)
                    frontier.append(nxt)
                    if len(pool) == size:
                        break
        return pool

    dense_graph = float((ds.adj > 0).mean()) > 0.5

    def scattered(order_of_candidates):
        pool = []
        for node in order_of_candidates:
            if node not in pool and all(ds.adj[node, o] == 0 for o in pool):
                pool.append(node)
            if len(pool) == size:
                break
        # 仅稠密图（Intel Lab 密度 0.898）下互不相邻的节点不足以凑满池；
        # 稀疏图保持原有行为，不补齐。
        if dense_graph:
            for node in order_of_candidates:
                if len(pool) == size:
                    break
                if node not in pool:
                    pool.append(node)
        return pool

    pools = {}
    for k, seed in enumerate(seeds):
        pools[f"bfs_{k}"] = bfs(ranked[k % len(ranked)])
        rng = np.random.default_rng(seed)
        pools[f"random_{k}"] = sorted(rng.choice(allowed, size=size, replace=False).tolist())
        rotated = ranked[k % len(ranked):] + ranked[: k % len(ranked)]
        pools[f"scattered_{k}"] = scattered(rotated)
    return pools


def subset_metrics(ds, recon, pool, subsets, steps, clim, initial_last):
    values = ds.values[ds.split.val].astype(np.float64)
    raw = ds.values_raw[ds.split.val]
    valid = ds.valid_mask[ds.split.val]
    n = ds.n_nodes
    task = np.full((len(subsets), len(steps)), np.nan)
    for i, subset in enumerate(subsets):
        mask = np.zeros((valid.shape[0], n), dtype=bool)
        mask[:, [pool[j] for j in subset]] = True
        est = recon.trajectory(
            values, valid, mask, climatology=clim, initial_last=initial_last, eval_steps=steps
        ).estimates[steps]
        pred = denormalize(est, ds.scaler)
        for j, t in enumerate(steps):
            task_val = fixed_domain_task_mae(pred[j], raw[t], np.ones(n, dtype=bool), mask[t])
            task[i, j] = np.nan if task_val is None else task_val
    return task


def ridge_fit(x, y, ridge):
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] = 0.0  # 截距不收缩
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def cross_validate(x, y, days, folds, ridge):
    unique_days = np.unique(days)
    fold_of_day = {d: i % folds for i, d in enumerate(unique_days)}
    pred = np.full(y.shape, np.nan)
    for fold in range(folds):
        test_cols = np.array([fold_of_day[d] == fold for d in days])
        train_cols = ~test_cols
        if train_cols.sum() == 0 or test_cols.sum() == 0:
            continue
        rows = np.repeat(np.arange(x.shape[0]), int(train_cols.sum()))
        coef = ridge_fit(x[rows], y[:, train_cols].ravel(), ridge)
        pred[:, test_cols] = (x @ coef)[:, None]
    return pred, fold_of_day


def kappa_of(y, pred):
    mask = np.isfinite(pred)
    return 1.0 - np.nansum((y - pred)[mask] ** 2) / np.nansum((y - np.nanmean(y)) ** 2)


def day_bootstrap(y, pred, days, unique_days, reps, rng):
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(unique_days), size=len(unique_days))
        cols = np.concatenate([np.flatnonzero(days == unique_days[d]) for d in pick])
        out.append(kappa_of(y[:, cols], pred[:, cols]))
    return np.array(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--experiment", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--combination", default="configs/combination.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((ROOT / args.experiment).read_text(encoding="utf-8"))
    combo = yaml.safe_load((ROOT / args.combination).read_text(encoding="utf-8"))
    size = int(combo.get("pool_size", 10))
    excluded = set(combo.get("exclude_nodes", []))
    ridge = float(combo.get("ridge", 1e-3))
    folds = int(combo.get("folds", 5))
    reps = int(combo.get("bootstrap", 10000))
    tau = float(combo.get("effect_threshold", 0.1))
    seeds = [int(s) for s in combo.get("pool_seeds", [2026, 2027, 2028])]

    fit_dir = ROOT / cfg["output_root"] / "recon_fit"
    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    ok, message = registry.verify_config_hash(params.get("config_sha256"), ROOT / args.experiment)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    ok, message, data_fp = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / cfg["processed_dir"]
    )
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr)
        return 1

    order = 2 if args.smoke else 3
    want_steps = 40 if args.smoke else int(combo.get("timesteps", 200))
    mode = "smoke" if args.smoke else "full"
    tag = f"05_combination_utility_{mode}_{qe_io.sha256_file_normalized(ROOT / args.experiment)[:8]}_{qe_io.sha256_file_normalized(ROOT / args.combination)[:8]}_{qe_io.sha256_file(fit_dir / 'params.json')[:8]}"
    out_path = ROOT / "reports" / f"{tag}.json"
    if out_path.exists() and not args.force:  # 覆盖保护在计算之前
        print(f"已存在 {out_path.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    allowed_keys = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    recon_cfg = ReconConfig(**{k: v for k, v in params["chosen"].items() if k in allowed_keys})
    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    model = LaplacianReconstructor(ds.laplacian_norm, recon_cfg)
    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))

    val_len = ds.split.val.stop - ds.split.val.start
    steps = np.unique(np.linspace(0, val_len - 1, want_steps).astype(int))
    clim = climatology_series(np.load(fit_dir / "climatology.npy"), ds.timestamps[ds.split.val])
    initial_last = last_valid_before(ds, ds.split.val.start)

    pools = build_pools(ds, variability, size, excluded, seeds[:1] if args.smoke else seeds)
    subsets = subsets_of(size, order)
    x = np.zeros((len(subsets), 1 + size + size * (size - 1) // 2))
    x[:, 0] = 1.0
    for r, subset in enumerate(subsets):
        for i in range(size):
            if i in subset:
                x[r, 1 + i] = 1.0
        for c, (i, j) in enumerate(itertools.combinations(range(size), 2)):
            if i in subset and j in subset:
                x[r, 1 + size + c] = 1.0

    results, t0 = {}, time.time()
    for name, pool in pools.items():
        task = subset_metrics(ds, model, pool, subsets, steps, clim, initial_last)
        keep = ~np.isnan(task).any(axis=0)
        steps_k = steps[keep]
        days = steps_k // 288
        unique_days = np.unique(days)

        entry = {
            "nodes": [ds.node_ids[i] for i in pool],
            "steps": [int(s) for s in steps_k],
            "timestamps": [str(ds.timestamps[ds.split.val][s]) for s in steps_k],
            "days": [int(d) for d in days],
            "subsets": len(subsets),
            "steps_requested": int(len(steps)),
            "steps_retained": int(len(steps_k)),
            "steps_dropped": [int(s) for s in steps[~keep]],
            "drop_reason": "该时刻真值缺失或全网掉线，任务 MAE 不可计算",
        }
        task_c = task[:, keep] - np.nanmean(task[:, keep], axis=0, keepdims=True)
        pred, fold_map = cross_validate(x, task_c, days, folds, ridge)
        kappa = kappa_of(task_c, pred)
        boots = day_bootstrap(task_c, pred, days, unique_days, (200 if args.smoke else reps), np.random.default_rng(2026))
        entry["task"] = {
            "kappa": float(kappa),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "u_abs_median": float(np.nanmedian(np.abs(task_c))),
            "folds": {int(d): int(f) for d, f in fold_map.items()},
        }
        triple = []
        if order >= 3:
            for col in range(task_c.shape[1]):
                for tri in itertools.combinations(range(size), 3):
                    total = 0.0
                    for r in range(4):
                        for chosen in itertools.combinations(tri, r):
                            total += (-1) ** (3 - len(chosen)) * task_c[subsets.index(tuple(sorted(chosen))), col]
                    triple.append(total)
        triple = np.abs(np.array(triple)) if triple else np.zeros(1)
        entry["triple"] = {
            "abs_mean": float(triple.mean()),
            "abs_median": float(np.median(triple)),
            "abs_p95": float(np.percentile(triple, 95)),
            "abs_max": float(triple.max()),
            "share_over_tau": float((triple > tau).mean()),
            "tau": tau,
        }
        results[name] = entry
        print(f"{name:<14} κ={kappa:.4f} CI=[{entry['task']['ci95'][0]:.4f},{entry['task']['ci95'][1]:.4f}] "
              f"三阶p95={entry['triple']['abs_p95']:.2e}")

    payload = {
        "protocol": "causal trajectory + time fixed effects + day-block CV/bootstrap",
        "stage": "当前数据集的初步证据（不冻结结论）",
        "mode": mode,
        "order": order,
        "steps_requested": int(len(steps)),
        "steps_retained_by_pool": {name: int(entry["steps_retained"]) for name, entry in results.items()},
        "config": {k: combo.get(k) for k in ("pool_size", "folds", "bootstrap", "effect_threshold", "pool_seeds")},
        "fingerprints": {
            "experiment_config": qe_io.sha256_file_normalized(ROOT / args.experiment),
            "combination_config": qe_io.sha256_file_normalized(ROOT / args.combination),
            "params": qe_io.sha256_file(fit_dir / "params.json"),
            "data": data_fp,
        },
        "script_sha256": qe_io.sha256_file(Path(__file__)),
        "results": results,
        "seconds": round(time.time() - t0, 1),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {out_path.name}（{payload['seconds']} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
