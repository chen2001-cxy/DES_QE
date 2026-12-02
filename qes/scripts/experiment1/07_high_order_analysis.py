"""方案 A（边际效用）+ 方案 B（二阶/三阶交互分解）的补充分析。

独立脚本：不改数据协议、不改重建器、不覆盖 04/05/06 的产物。
复用 `scripts/experiment1/05_combination_utility.py` 的池构造与因果轨迹评价，
在 ≤3 阶集合上做 Möbius 分解、上下文边际效用、交通状态分层与阈值敏感性。

用法：
    python scripts/experiment1/07_high_order_analysis.py --smoke --force
    python scripts/experiment1/07_high_order_analysis.py --force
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

from qe import combine, registry  # noqa: E402
from qe import io as qe_io  # noqa: E402
from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, climatology_series  # noqa: E402
from qe.select import _greedy_pick, train_variability  # noqa: E402
from qe.splits import natural_day_labels  # noqa: E402


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "experiment1" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _safe_mean(values: np.ndarray) -> float:
    mask = np.isfinite(values)
    return float(values[mask].mean()) if mask.any() else np.nan


def state_thresholds(ds) -> tuple[float, float]:
    """只用训练段统计速度与一步变化的分位数（避免测试段挑选）。"""
    raw = ds.values_raw[ds.split.train]
    valid = ds.valid_mask[ds.split.train]
    speed = np.array([_safe_mean(np.where(valid[t], raw[t], np.nan)) for t in range(raw.shape[0])])
    delta = np.array(
        [_safe_mean(np.abs(np.where(valid[t] & valid[t - 1], raw[t] - raw[t - 1], np.nan))) for t in range(1, raw.shape[0])]
    )
    return float(np.nanquantile(speed, 0.33)), float(np.nanquantile(delta, 0.67))


def label_states(ds, steps: np.ndarray, speed_q: float, delta_q: float) -> list[str]:
    raw = ds.values_raw[ds.split.val]
    valid = ds.valid_mask[ds.split.val]
    labels = []
    for t in steps:
        speed = _safe_mean(np.where(valid[t], raw[t], np.nan))
        if t >= 1 and valid[t].any() and valid[t - 1].any():
            delta = _safe_mean(np.abs(np.where(valid[t] & valid[t - 1], raw[t] - raw[t - 1], np.nan)))
        else:
            delta = 0.0
        if delta >= delta_q:
            labels.append("fast_change")
        elif speed <= speed_q:
            labels.append("low_level")
        else:
            labels.append("normal")
    return labels


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--experiment", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--combination", default="configs/combination.yaml")
    parser.add_argument("--high-order", default="configs/high_order.yaml")
    args = parser.parse_args(argv)

    exp_path = ROOT / args.experiment
    combo_path = ROOT / args.combination
    ho_path = ROOT / args.high_order
    exp = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    combo_cfg = yaml.safe_load(combo_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(ho_path.read_text(encoding="utf-8"))
    dataset_tag = str(exp["dataset"]).replace("-", "")

    size = int(combo_cfg.get("pool_size", 10))
    seeds = [int(s) for s in combo_cfg.get("pool_seeds", [2026, 2027, 2028])]
    excluded = set(combo_cfg.get("exclude_nodes", []))
    steps_wanted = 40 if args.smoke else int(cfg.get("timesteps", 200))
    reps = 200 if args.smoke else int(cfg.get("bootstrap", 10000))

    fit_dir = ROOT / exp["output_root"] / "recon_fit"
    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    ok, message = registry.verify_config_hash(params.get("config_sha256"), exp_path)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    ok, message, data_fp = registry.verify_data_fingerprint(params.get("data_fingerprint"), ROOT / exp["processed_dir"])
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr)
        return 1

    allowed = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    recon_cfg = ReconConfig(**{k: v for k, v in params["chosen"].items() if k in allowed})
    ds = load_dataset(exp["dataset"], root=ROOT, processed_dir=str(ROOT / exp["processed_dir"]))
    model = LaplacianReconstructor(ds.laplacian_norm, recon_cfg)
    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))
    val_len = ds.split.val.stop - ds.split.val.start
    steps = np.unique(np.linspace(0, val_len - 1, steps_wanted).astype(int))
    clim = climatology_series(np.load(fit_dir / "climatology.npy"), ds.timestamps[ds.split.val])
    initial_last = last_valid_before(ds, ds.split.val.start)

    tag = "smoke" if args.smoke else "full"
    out_json = ROOT / "reports" / (
        f"07_{dataset_tag}_high_order_{tag}_"
        f"{qe_io.sha256_file_normalized(exp_path)[:8]}_"
        f"{qe_io.sha256_file_normalized(combo_path)[:8]}_"
        f"{qe_io.sha256_file_normalized(ho_path)[:8]}_"
        f"{qe_io.sha256_file(fit_dir / 'params.json')[:8]}_"
        f"{qe_io.sha256_file(Path(__file__))[:8]}.json"
    )
    out_npz = out_json.with_suffix(".npz")
    if out_json.exists() and not args.force:
        print(f"已存在 {out_json.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    mod05 = load_script("combo05", "05_combination_utility.py")
    pools = mod05.build_pools(ds, variability, size, excluded, seeds[:1] if args.smoke else seeds)
    isolated = [int(i) for i in np.flatnonzero(ds.node_is_isolated)]
    pool_isolation = {
        name: [int(i) for i in pool if int(i) in isolated] for name, pool in pools.items()
    }
    subsets = mod05.subsets_of(size, 3)
    subset_index = {tuple(sorted(s)): k for k, s in enumerate(subsets)}
    triples = [s for s in subsets if len(s) == 3]
    pairs = [s for s in subsets if len(s) == 2]
    speed_q, delta_q = state_thresholds(ds)

    # 先验协方差上的贪心顺序（用于构造"Greedy 上下文"）
    sigma = np.linalg.inv(recon_cfg.alpha * ds.laplacian_norm + recon_cfg.beta * np.eye(ds.n_nodes))
    diag = np.diag(sigma).copy()

    results, arrays, cases = {}, {}, []
    t0 = time.time()
    timing = {"generation": 0.0, "stats": 0.0}
    for name, pool in pools.items():
        _gt = time.perf_counter()
        task = mod05.subset_metrics(ds, model, pool, subsets, steps, clim, initial_last)
        timing["generation"] += time.perf_counter() - _gt
        keep = ~np.isnan(task).any(axis=0)
        steps_k = steps[keep]
        days = natural_day_labels(ds.timestamps[ds.split.val])[steps_k]
        task_k = task[:, keep]
        U = task_k[0][None, :] - task_k  # 空集为参考；U(∅)=0
        labels = label_states(ds, steps_k, speed_q, delta_q)

        def u_at(subset, col):
            return U[subset_index[tuple(sorted(subset))], col]

        # ---------- 方案 B：交互分解 ----------
        i1 = {s: np.array([u_at(s, c) - u_at((), c) for c in range(U.shape[1])]) for s in subsets if len(s) == 1}
        i2 = {}
        for s in pairs:
            i, j = s
            i2[s] = np.array([
                u_at(s, c) - u_at((i,), c) - u_at((j,), c) + u_at((), c) for c in range(U.shape[1])
            ])
        i3 = {}
        for s in triples:
            i, j, k = s
            i3[s] = np.array([
                u_at(s, c)
                - u_at((i, j), c) - u_at((i, k), c) - u_at((j, k), c)
                + u_at((i,), c) + u_at((j,), c) + u_at((k,), c)
                - u_at((), c)
                for c in range(U.shape[1])
            ])

        i3_mat = np.stack(list(i3.values()))
        i3_flat = i3_mat.ravel()
        i3_days = np.tile(days, i3_mat.shape[0])
        mean_i3 = float(i3_flat.mean())
        boots = np.array(combine.day_block_bootstrap(i3_flat, i3_days, reps, 2027))
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

        abs_i3 = np.abs(i3_mat)
        thresholds = [float(x) for x in cfg.get("thresholds", [0.001, 0.01, 0.05, 0.1])]
        share = {str(t): float((abs_i3 > t).mean()) for t in thresholds}
        rel = abs_i3 / np.maximum(np.abs(U[[subset_index[s] for s in triples]]), float(cfg.get("eps", 1e-9)))
        rel_share = {str(t): float((rel > t).mean()) for t in cfg.get("relative_thresholds", [0.01, 0.05, 0.1])}

        by_state = {}
        for state in ("normal", "fast_change", "low_level"):
            cols = np.array([c for c, lab in enumerate(labels) if lab == state])
            if cols.size == 0:
                continue
            block = i3_mat[:, cols].ravel()
            b = np.array(combine.day_block_bootstrap(block, np.tile(days[cols], i3_mat.shape[0]), reps, 2028))
            by_state[state] = {
                "n_steps": int(cols.size),
                "mean": float(block.mean()),
                "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            }

        # ---------- 方案 A：边际效用 ----------
        pool_ids = [pool[i] for i in range(len(pool))]
        forbidden = np.ones(ds.n_nodes, dtype=bool)
        forbidden[pool_ids] = False
        order = _greedy_pick(sigma.copy(), diag.copy(), np.ones(ds.n_nodes), min(2, len(pool_ids)), 1 - recon_cfg.beta, forbidden)
        local_of = {node: idx for idx, node in enumerate(pool_ids)}
        order_local = [local_of[node] for node in order]
        greedy_ctx = [tuple(sorted(order_local[:1])), tuple(sorted(order_local[:2]))]

        rng = np.random.default_rng(2029)
        random_ctx = []
        for _ in range(int(cfg.get("random_contexts", 3))):
            for s in (1, 2):
                idx = rng.choice(len(pool), size=s, replace=False)
                random_ctx.append(tuple(sorted(int(x) for x in idx)))

        contexts = {"empty": [()], "greedy": greedy_ctx, "random": random_ctx}
        margins = {}
        for kind, ctx_list in contexts.items():
            for ctx in ctx_list:
                if len(ctx) > 2:
                    continue
                for node in range(len(pool)):
                    if node in ctx:
                        continue
                    vals = np.array([u_at(tuple(sorted(ctx + (node,))), c) - u_at(ctx, c) for c in range(U.shape[1])])
                    key = f"{kind}_{len(ctx)}"
                    margins.setdefault(key, []).extend(vals.tolist())

        margin_stats = {
            key: {
                "n": len(vals),
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "sign_stability": float(np.mean(np.sign(vals) == np.sign(np.mean(vals)))),
            }
            for key, vals in margins.items()
        }

        # ---------- 典型正/负互补案例 ----------
        flat = [(abs(float(i3[s][c])), s, c, float(i3[s][c])) for s in triples for c in range(i3[s].size)]
        flat.sort(reverse=True)
        for _, s, c, value in flat[:5]:
            cases.append({
                "pool": name,
                "nodes": [str(ds.node_ids[pool[i]]) for i in s],
                "step": int(steps_k[c]),
                "timestamp": str(ds.timestamps[ds.split.val][steps_k[c]]),
                "state": labels[c],
                "U_S": float(u_at(s, c)),
                "I2_sum": float(sum(i2[(a, b)][c] for a, b in itertools.combinations(s, 2))),
                "I1_sum": float(sum(i1[(a,)][c] for a in s)),
                "I3": value,
            })

        results[name] = {
            "nodes": [int(x) for x in pool_ids],
            "steps": int(len(steps_k)),
            "i1_mean": {str(k): float(v.mean()) for k, v in i1.items()},
            "i2_mean": {str(k): float(v.mean()) for k, v in i2.items()},
            "i3": {
                "mean": mean_i3,
                "median_abs": float(np.median(np.abs(i3_flat))),
                "p95_abs": float(np.percentile(np.abs(i3_flat), 95)),
                "max_abs": float(np.abs(i3_flat).max()),
                "ci95": ci,
                "share_over": share,
                "over_counts": {str(t): int((abs_i3 > t).sum()) for t in thresholds},
                "n": int(i3_flat.size),
                "relative_share": rel_share,
                "by_state": by_state,
            },
            "marginals": margin_stats,
        }
        arrays[name] = {
            "U": U.astype(np.float64),
            "I3": i3_mat.astype(np.float64),
            "steps": steps_k,
            "days": days,
            "labels": np.array(labels),
            "nodes": np.array(pool_ids),
        }
        print(f"{name:<12} I3 mean={mean_i3:.3e} CI=[{ci[0]:.2e},{ci[1]:.2e}] "
              f"share>0.01={share.get('0.01', 0):.3f}")

    timing["total"] = round(time.time() - t0, 1)
    timing["stats"] = round(timing["total"] - timing["generation"], 1)
    timing["generation"] = round(timing["generation"], 1)

    # 结论分类
    # 结论规则：用实际超阈计数决定措辞，不把结论写死
    min_tau = min(float(t) for t in cfg.get("thresholds", [0.001]))
    over = sum(int(r["i3"]["over_counts"].get(str(min_tau), 0)) for r in results.values())
    total = sum(int(r["i3"]["n"]) for r in results.values())
    significant = [
        n for n, r in results.items()
        if abs(r["i3"]["mean"]) >= min_tau and not (r["i3"]["ci95"][0] <= 0 <= r["i3"]["ci95"][1])
    ]
    label = combine.interaction_conclusion(
        [int(r["i3"]["over_counts"].get(str(min_tau), 0)) for r in results.values()],
        [int(r["i3"]["n"]) for r in results.values()],
        min_tau,
        significant,
    )

    payload = {
        "stage": "第一阶段补充分析（方案 A/B）",
        "mode": tag,
        "config": cfg,
        "script_sha256": qe_io.sha256_file(Path(__file__)),
        "code_identity": {
            "combine": qe_io.sha256_file(ROOT / "src/qe/combine.py"),
            "05_combination_utility": qe_io.sha256_file(ROOT / "scripts/experiment1/05_combination_utility.py"),
            "recon": qe_io.sha256_file(ROOT / "src/qe/recon.py"),
            "metrics": qe_io.sha256_file(ROOT / "src/qe/metrics.py"),
        },
        "fingerprints": {
            "experiment_config": qe_io.sha256_file_normalized(exp_path),
            "params": qe_io.sha256_file(fit_dir / "params.json"),
            "data": data_fp,
            "combination_config": qe_io.sha256_file_normalized(combo_path),
            "high_order_config": qe_io.sha256_file_normalized(ho_path),
        },
        "dataset": exp["dataset"],
        "pool_isolation": pool_isolation,
        "pool_seeds": seeds if not args.smoke else seeds[:1],
        "state_thresholds": {"speed_low": speed_q, "delta_high": delta_q},
        "results": results,
        "cases": cases,
        "conclusion": label,
        "seconds": round(time.time() - t0, 1),
        "timings": timing,
    }
    np.savez_compressed(out_npz, **{f"{n}_{k}": v for n, d in arrays.items() for k, v in d.items()})
    payload["npz_sha256"] = qe_io.sha256_file(out_npz)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结论：{label}")
    print(f"写入 {out_json.name}（{payload['seconds']} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
