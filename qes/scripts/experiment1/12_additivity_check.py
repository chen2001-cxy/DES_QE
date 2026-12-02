"""检查点 D：α = 0 时共同历史当步集合效用的可加性核验。

只做小范围验证，不跑完整 07/08、不建 09 缓存、不训练集合模型。

协议
----
- 冻结重建器（当前 PEMS-BAY 参数，要求 α = 0）；
- 固定历史：每步的观测集合由预先给定的策略产生，各候选集合**共享同一历史**；
- 只改变当步集合 S，评价用固定分母任务 MAE（已观测误差记 0、分母固定）；
- 计算 U(S) = L(∅) − L(S)，检查
  U(S) 与 Σ_{i∈S} U({i})、二阶/三阶 Möbius 交互是否只剩浮点误差。

容差只用于验证数值实现，不对应任何业务阈值。

用法：
    python scripts/experiment1/12_additivity_check.py --config configs/experiment_bay_v2.yaml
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
from qe.combine import mobius  # noqa: E402
from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.metrics import denormalize, fixed_domain_task_mae  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, build_climatology, climatology_series  # noqa: E402
from qe.select import train_variability  # noqa: E402

TOLERANCE = 1e-9  # 绝对容差（原始速度单位），仅用于数值正确性


def history_masks(steps: int, n_nodes: int, k: int, seed: int) -> np.ndarray:
    """固定的历史观测策略：每步随机选 k 个节点。k=0 表示空历史。"""
    masks = np.zeros((steps, n_nodes), dtype=bool)
    if k <= 0:
        return masks
    rng = np.random.default_rng(seed)
    for t in range(steps):
        masks[t, rng.choice(n_nodes, size=k, replace=False)] = True
    return masks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="α=0 当步效用可加性核验")
    parser.add_argument("--config", default="configs/experiment_bay_v2.yaml")
    parser.add_argument("--contexts", type=int, default=3, help="验证的上下文（时间点）数")
    parser.add_argument("--history-seeds", type=int, nargs="+", default=[0], help="历史策略种子")
    parser.add_argument("--histories", type=int, nargs="+", default=[0, 8, 32], help="每步历史观测数（0=空历史）")
    parser.add_argument("--pool-size", type=int, default=5)
    parser.add_argument("--force", action="store_true", help="覆盖已有输出")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    params_path = ROOT / cfg["output_root"] / "recon_fit" / "params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    # 身份校验：配置哈希与数据指纹必须与冻结参数一致，否则拒绝核验。
    ok, message = registry.verify_config_hash(params.get("config_sha256"), ROOT / args.config)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    ok, message, data_fp = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / cfg["processed_dir"]
    )
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr)
        return 1

    tag = f"{qe_io.sha256_file_normalized(ROOT / args.config)[:8]}_{qe_io.sha256_file(params_path)[:8]}"
    out = ROOT / "reports" / f"12_additivity_check_alpha0_{tag}.json"
    if out.exists() and not args.force:
        print(f"已存在 {out.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    chosen = params["chosen"]
    recon_cfg_keys = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    recon_cfg = ReconConfig(**{k: v for k, v in chosen.items() if k in recon_cfg_keys})
    if abs(recon_cfg.alpha) > 0:
        print(f"当前冻结参数 α={recon_cfg.alpha} ≠ 0；本核验只适用于 α=0。", file=sys.stderr)
        return 1

    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    part = ds.split.val
    n_val = part.stop - part.start
    values = ds.values[part].astype(np.float64)
    valid = ds.valid_mask[part]
    raw = ds.values_raw[part]
    timestamps = ds.timestamps[part]
    clim_table = build_climatology(ds.values, ds.valid_mask, ds.timestamps, ds.split_range("train"))
    clim_all = climatology_series(clim_table, timestamps)
    initial_last = last_valid_before(ds, part.start)
    model = LaplacianReconstructor(ds.laplacian_norm, recon_cfg)

    # 候选节点池：包含孤立节点（若存在）与至少一个在上下文处缺失的节点
    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))
    isolated = [int(i) for i in np.flatnonzero(ds.node_is_isolated)]
    ranked = np.argsort(variability)[::-1]
    # 上下文：显式包含“当步有缺失”的时刻（否则 BAY 的低缺失率几乎碰不到），再补一个无缺失时刻
    missing_steps = [int(t) for t in np.flatnonzero(~valid.all(axis=1)) if t >= 60]
    context_list: list[int] = []
    if missing_steps:
        context_list.append(missing_steps[0])
        context_list.append(missing_steps[len(missing_steps) // 2])
    normal = int(round(0.6 * (n_val - 1)))
    while normal in context_list and normal < n_val - 2:
        normal += 13
    context_list.append(normal)
    context_ts = np.unique(np.asarray(context_list, dtype=int))[: max(args.contexts, 1)]

    def evaluate_at(t: int, history: np.ndarray, subset: tuple[int, ...]) -> float:
        masks = np.zeros((t + 1, ds.n_nodes), dtype=bool)
        masks[:t] = history
        if subset:
            masks[t, list(subset)] = True
        est = model.trajectory(
            values[: t + 1], valid[: t + 1], masks,
            climatology=clim_all[: t + 1], initial_last=initial_last, eval_steps=[t],
        ).estimates[t]
        pred = denormalize(est, ds.scaler)
        value = fixed_domain_task_mae(pred, raw[t], np.ones(ds.n_nodes, dtype=bool), masks[t])
        if value is None:
            raise SystemExit(f"t={t} 没有有效评价单元")
        return float(value)

    records = []
    worst = 0.0
    worst_pair = 0.0
    worst_triple = 0.0
    t_start = time.perf_counter()
    for t in context_ts:
        t = int(t)
        # 池：孤立节点 + 在 t 处缺失的节点 + 变异性靠前的节点
        pool: list[int] = []
        if isolated:
            pool.append(int(isolated[0]))
        missing = [int(i) for i in np.flatnonzero(~valid[t]) if int(i) not in pool]
        pool.extend(missing[:1])
        for node in ranked:
            if int(node) not in pool:
                pool.append(int(node))
            if len(pool) >= args.pool_size:
                break
        pool = pool[: args.pool_size]

        subsets = [tuple(sorted(c)) for r in range(0, len(pool) + 1)
                   for c in itertools.combinations(pool, r)]
        for k_hist in args.histories:
            for seed in args.history_seeds:
                history = history_masks(t, ds.n_nodes, k_hist, seed)
                base = evaluate_at(t, history, ())
                utilities = {s: base - evaluate_at(t, history, s) for s in subsets}
                singles = {i: utilities[(i,)] for i in pool}
                max_add = 0.0
                for s in subsets:
                    if len(s) >= 2:
                        residual = abs(utilities[s] - sum(singles[i] for i in s))
                        max_add = max(max_add, residual)
                i2 = max(abs(mobius(lambda s, u=utilities: u[tuple(sorted(s))], (i, j)))
                         for i, j in itertools.combinations(pool, 2))
                i3 = max(abs(mobius(lambda s, u=utilities: u[tuple(sorted(s))], (i, j, k)))
                         for i, j, k in itertools.combinations(pool, 3))
                worst = max(worst, max_add)
                worst_pair = max(worst_pair, i2)
                worst_triple = max(worst_triple, i3)
                records.append({
                    "t": t,
                    "timestamp": str(timestamps[t]),
                    "history_k": int(k_hist),
                    "history_seed": int(seed),
                    "pool": [int(i) for i in pool],
                    "pool_missing_at_t": [int(i) for i in pool if not valid[t, i]],
                    "subsets": len(subsets),
                    "base_mae": round(base, 6),
                    "max_additivity_residual": max_add,
                    "max_abs_i2": i2,
                    "max_abs_i3": i3,
                })
                print(f"t={t} hist_k={k_hist} seed={seed} 池={pool} "
                      f"加性残差={max_add:.2e} |I2|max={i2:.2e} |I3|max={i3:.2e}")

    elapsed = time.perf_counter() - t_start
    passed = worst <= TOLERANCE and worst_pair <= TOLERANCE and worst_triple <= TOLERANCE

    payload = {
        "checkpoint": "D",
        "dataset": cfg["dataset"],
        "protocol": "common history, single-step set change, fixed denominator task MAE",
        "reconstructor": recon_cfg.as_dict(),
        "tolerance": TOLERANCE,
        "tolerance_note": "仅用于数值实现验证，不对应业务阈值",
        "contexts": [int(t) for t in context_ts],
        "histories": args.histories,
        "history_seeds": args.history_seeds,
        "pool_size": args.pool_size,
        "subsets_per_context": int(len(subsets)),
        "batches": int(len(context_ts) * len(args.histories) * len(args.history_seeds)),
        "set_evaluations": int(len(context_ts) * len(args.histories) * len(args.history_seeds) * len(subsets)),
        "base_evaluations": int(len(context_ts) * len(args.histories) * len(args.history_seeds)),
        "max_additivity_residual": worst,
        "max_abs_i2": worst_pair,
        "max_abs_i3": worst_triple,
        "passed": bool(passed),
        "records": records,
        "seconds": round(elapsed, 2),
        "fingerprints": {
            "config": qe_io.sha256_file_normalized(ROOT / args.config),
            "params": qe_io.sha256_file(params_path),
            "data": data_fp,
            "script": qe_io.sha256_file(Path(__file__)),
        },
        "identity_checks": {
            "config_hash_verified": True,
            "data_fingerprint_verified": True,
        },
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n最大加性残差 {worst:.2e} | 最大 |I2| {worst_pair:.2e} | 最大 |I3| {worst_triple:.2e} "
          f"| 容差 {TOLERANCE:.0e} → {'PASS' if passed else 'FAIL'}")
    print(f"写入 {out.relative_to(Path(ROOT))}（{elapsed:.1f}s）")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
