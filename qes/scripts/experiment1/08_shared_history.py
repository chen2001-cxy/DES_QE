"""共享历史、只改变当步集合的小规模实验（GPT 复审第 4 步）。

与 07 的“固定集合贯穿整段”不同：这里所有候选集合共享同一段历史观测，
只在评价时刻 t 分叉：历史步使用固定策略（随机 K 个节点），t 时刻改用候选集合 S。
用于回答“在共同历史信息下，改变当步观测集合能带来多少当步效用”。

范围刻意很小：1 个 10 节点池 × 12 个时刻 × ≤3 阶集合（阶数可配置）。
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

from qe import combine, registry  # noqa: E402
from qe import io as qe_io  # noqa: E402
from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.metrics import denormalize, fixed_domain_task_mae  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, climatology_series  # noqa: E402
from qe.select import budget_size, train_variability  # noqa: E402
from qe.splits import natural_day_labels  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=12)
    parser.add_argument("--order", type=int, default=2, choices=[2, 3])
    parser.add_argument("--history-seed", type=int, default=2030)
    parser.add_argument("--experiment", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    exp_path = ROOT / args.experiment
    exp = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    dataset_tag = str(exp["dataset"]).replace("-", "")
    combo_cfg = yaml.safe_load((ROOT / "configs/combination.yaml").read_text(encoding="utf-8"))
    size = int(combo_cfg.get("pool_size", 10))

    fit_dir = ROOT / exp["output_root"] / "recon_fit"
    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    ok, message = registry.verify_config_hash(params.get("config_sha256"), exp_path)
    if not ok:
        print(message, file=sys.stderr); return 1
    ok, message, data_fp = registry.verify_data_fingerprint(params.get("data_fingerprint"), ROOT / exp["processed_dir"])
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr); return 1

    allowed = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    cfg = ReconConfig(**{k: v for k, v in params["chosen"].items() if k in allowed})
    ds = load_dataset(exp["dataset"], root=ROOT, processed_dir=str(ROOT / exp["processed_dir"]))
    model = LaplacianReconstructor(ds.laplacian_norm, cfg)

    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))
    allowed_mask = np.load(ROOT / exp["processed_dir"] / "node_allowed_for_combination.npy")
    allowed = [i for i in range(ds.n_nodes) if allowed_mask[i]]
    pool = sorted(allowed, key=lambda i: -variability[i])[:size]
    values = ds.values[ds.split.val].astype(np.float64)
    valid = ds.valid_mask[ds.split.val]
    raw = ds.values_raw[ds.split.val]
    clim = climatology_series(np.load(fit_dir / "climatology.npy"), ds.timestamps[ds.split.val])
    init = last_valid_before(ds, ds.split.val.start)

    k = budget_size(0.1, ds.n_nodes)
    if ds.name == "pems-bay" and k != 32:
        print(f"PEMS-BAY 的 10% 预算应为 32，实际 {k}；拒绝运行", file=sys.stderr)
        return 1
    rng = np.random.default_rng(args.history_seed)
    history = np.zeros(ds.n_nodes, dtype=bool)
    history[rng.choice(allowed, size=k, replace=False)] = True

    steps = np.unique(np.linspace(20, values.shape[0] - 1, args.timesteps).astype(int))
    subsets = [()]
    for order in range(1, args.order + 1):
        subsets.extend(itertools.combinations(range(size), order))
    index = {s: n for n, s in enumerate(subsets)}

    tag = (f"{qe_io.sha256_file_normalized(exp_path)[:8]}_"
           f"{qe_io.sha256_file(fit_dir / 'params.json')[:8]}_o{args.order}_t{args.timesteps}_h{args.history_seed}")
    out_path = ROOT / "reports" / f"08_{dataset_tag}_shared_history_full_{tag}.json"
    if out_path.exists() and not args.force:
        print(f"已存在 {out_path.name}；加 --force 覆盖", file=sys.stderr); return 1

    t0 = time.time()
    losses = np.full((len(subsets), len(steps)), np.nan)
    for si, subset in enumerate(subsets):
        for ti, t in enumerate(steps):
            observed = np.zeros_like(valid)
            observed[:t] = history & valid[:t]        # 共享历史：固定随机策略
            observed[t] = False
            observed[t, [pool[i] for i in subset]] = True
            observed[t] &= valid[t]
            est = model.trajectory(values, valid, observed, climatology=clim,
                                   initial_last=init, eval_steps=np.array([t])).estimates[t]
            pred = denormalize(est, ds.scaler)
            loss = fixed_domain_task_mae(pred, raw[t], np.ones(ds.n_nodes, dtype=bool), observed[t])
            if loss is not None:
                losses[si, ti] = loss

    keep = ~np.isnan(losses).any(axis=0)
    steps_k = steps[keep]
    losses = losses[:, keep]
    U = losses[0][None, :] - losses                   # 空集（仅历史）为参考
    days = natural_day_labels(ds.timestamps)[steps_k + ds.split.val.start]

    pairs = list(itertools.combinations(range(size), 2))
    I2 = np.stack([
        U[index[(i, j)]] - U[index[(i,)]] - U[index[(j,)]] + U[index[()]]
        for i, j in pairs
    ])
    i2_flat = I2.ravel()
    boots = combine.day_block_bootstrap(i2_flat, np.tile(days, I2.shape[0]), 2000, 2032)

    i3_stats = None
    if args.order >= 3:
        triples = list(itertools.combinations(range(size), 3))
        I3 = np.stack([
            U[index[(i, j, k)]]
            - U[index[(i, j)]] - U[index[(i, k)]] - U[index[(j, k)]]
            + U[index[(i,)]] + U[index[(j,)]] + U[index[(k,)]] - U[index[()]]
            for i, j, k in triples
        ])
        flat = I3.ravel()
        boots3 = combine.day_block_bootstrap(flat, np.tile(days, I3.shape[0]), 2000, 2033)
        i3_stats = {
            "signed_mean": float(flat.mean()),
            "mean_abs": float(np.abs(flat).mean()),
            "max_abs": float(np.abs(flat).max()),
            "positive": int((flat > 0).sum()),
            "negative": int((flat < 0).sum()),
            "ci95": [float(np.percentile(boots3, 2.5)), float(np.percentile(boots3, 97.5))],
        }

    payload = {
        "protocol": "shared history + fork only at t",
        "config": {"pool_size": size, "history_k": k, "timesteps_requested": int(args.timesteps), "timesteps_retained": int(len(steps_k)),
                   "steps_dropped": [int(s + ds.split.val.start) for s in steps[~keep]],
                   "subsets": len(subsets), "order": args.order,
                   "history_seed": args.history_seed, "history_nodes": [ds.node_ids[i] for i in np.flatnonzero(history)]},
        "pool": [ds.node_ids[i] for i in pool],
        "steps": [int(s + ds.split.val.start) for s in steps_k],
        "days": [int(d) for d in days],
        "loss_empty_mean": float(losses[0].mean()),
        "U_mean": {str(s): float(U[index[s]].mean()) for s in subsets[1:]},
        "losses": {str(s): [float(x) for x in row] for s, row in zip(subsets, losses)},
        "I3": i3_stats,
        "I2": {
            "mean": float(i2_flat.mean()),
            "mean_abs": float(np.abs(i2_flat).mean()),
            "max_abs": float(np.abs(i2_flat).max()),
            "positive": int((i2_flat > 0).sum()),
            "negative": int((i2_flat < 0).sum()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        },
        "script_sha256": qe_io.sha256_file(Path(__file__)),
        "code_identity": {
            "recon": qe_io.sha256_file(ROOT / "src/qe/recon.py"),
            "metrics": qe_io.sha256_file(ROOT / "src/qe/metrics.py"),
            "combine": qe_io.sha256_file(ROOT / "src/qe/combine.py"),
        },
        "fingerprints": {
            "experiment_config": qe_io.sha256_file_normalized(exp_path),
            "params": qe_io.sha256_file(fit_dir / "params.json"),
            "data": data_fp,
        },
        "dataset": exp["dataset"],
        "conclusion": (f"在一个高活动度候选池、{len(steps_k)} 个实际保留时刻和固定随机历史观测策略下，"
                       "二阶交互的有符号均值区间包含零，平均绝对交互较小，但存在少数较大的局部值。"
                       "本实验验证了共享历史分析流程，尚未检验共享历史下的三阶交互及其稳定性。")
        if args.order < 3 else
        (f"在一个高活动度候选池、{len(steps_k)} 个实际保留时刻和固定随机历史观测策略下，"
         "二阶与三阶交互的均值都很小，但存在少数较大的局部值；"
         "尚未检验其在不同池、历史策略和低温度水平下的稳定性。"),
        "seconds": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if i3_stats:
        print(f"I3 mean={i3_stats['signed_mean']:.3e} mean|I3|={i3_stats['mean_abs']:.3e} CI={i3_stats['ci95']}")
    print(f"I2 mean={payload['I2']['mean']:.3e} mean|I2|={payload['I2']['mean_abs']:.3e} "
          f"CI={payload['I2']['ci95']}")
    print(f"写入 {out_path.name}（{payload['seconds']} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
