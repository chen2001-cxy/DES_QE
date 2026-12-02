"""在验证集上选择重建器超参数，并把选定参数（含气候态表）冻结。

协议（GPT 10 §3.3 唯一版本）：
1. 完整网格：10 个 α × 4 β × 5 先验 = 200 组，**全部**用同样的扫描种子（默认 0/1/2）；
2. 保存全网格逐种子 MAE/RMSE、均值、标准差，不只保存前 20 名；
3. Top-5 精化使用**额外的独立种子**（默认 3/4），与扫描种子分开记录；
4. 覆盖旧参数前，把旧 params/climatology/配置副本归档到 history/<config8>_<params8>/；
5. 输出 α 敏感性表与耗时统计。

阅读提示
--------
输入数据产物 + 实验配置 → 输出 runs/recon_fit/params.json 与 climatology.npy。
只在验证段选参（200 组网格 × 种子 0–2，前 5 名用种子 3–4 精化）；测试段不参与。
改实验配置会使配置哈希变化，04 会拒绝旧参数，因此必须重跑本脚本。
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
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
from qe.metrics import trajectory_metrics  # noqa: E402
from qe.recon import (  # noqa: E402
    LaplacianReconstructor,
    ReconConfig,
    build_climatology,
    climatology_series,
)
from qe.select import budget_size  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="选择并冻结重建器超参数")
    parser.add_argument("--config", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--grid-limit",
        type=int,
        default=0,
        help="只扫网格的前 N 组（检查点 B 试跑用；0 表示不限制）",
    )
    return parser.parse_args(argv)


def random_masks(n_steps: int, n_nodes: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    masks = np.zeros((n_steps, n_nodes), dtype=bool)
    for t in range(n_steps):
        masks[t, rng.choice(n_nodes, size=k, replace=False)] = True
    return masks


def evaluate(ds, part: str, config: ReconConfig, observed: np.ndarray, cache: dict) -> dict:
    slicer = ds.split.get(part)
    values = ds.values[slicer].astype(np.float64)
    valid = ds.valid_mask[slicer]
    raw = ds.values_raw[slicer]
    clim = cache[part]["climatology"] if config.needs_climatology else None
    est = LaplacianReconstructor(ds.laplacian_norm, config).trajectory(
        values, valid, observed, climatology=clim, initial_last=cache[part]["initial_last"]
    ).estimates
    return trajectory_metrics(est, raw, valid, observed, ds.scaler).as_dict()


def archive_previous(fit_dir: Path, config_path: Path, runs_root: Path) -> dict | None:
    """覆盖前归档旧参数。不能把当前配置冒充成旧配置。

    - 旧配置与当前配置哈希一致时，才存 `experiment_config.yaml` 作为旧配置快照；
    - 不一致时存 `current_config_at_archive.yaml`，并标记 `old_config_snapshot_available: false`；
    - 关联基线只保留"逐次 JSON 里记录的参数哈希等于旧 params 哈希"的运行目录。
    """
    params = fit_dir / "params.json"
    if not params.is_file():
        return None
    params_hash = qe_io.sha256_file(params)
    meta = json.loads(params.read_text(encoding="utf-8"))
    old_config_hash = str(meta.get("config_sha256", "unknown"))
    current_config_hash = qe_io.sha256_file_normalized(config_path)
    dest = fit_dir / "history" / f"{old_config_hash[:8]}_{params_hash[:8]}"
    dest.mkdir(parents=True, exist_ok=True)

    files: list[dict] = []

    def copy_into(name: str, source: Path) -> None:
        if not source.is_file():
            return
        shutil.copy2(source, dest / name)
        files.append({
            "name": name,
            "bytes": int((dest / name).stat().st_size),
            "sha256": qe_io.sha256_artifact(dest / name),
        })

    copy_into("params.json", params)
    copy_into("climatology.npy", fit_dir / "climatology.npy")

    snapshot_available = current_config_hash == old_config_hash
    if snapshot_available:
        copy_into("experiment_config.yaml", config_path)
    else:
        copy_into("current_config_at_archive.yaml", config_path)

    linked: list[dict] = []
    baseline_dir = runs_root / "baselines"
    if baseline_dir.is_dir():
        for run_dir in sorted(p for p in baseline_dir.iterdir() if p.is_dir()):
            for run_json in sorted(run_dir.glob("*.json")):
                try:
                    payload = json.loads(run_json.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                fingerprints = payload.get("fingerprints") or {}
                if fingerprints.get("recon_params_sha256") == params_hash:
                    linked.append({"run": run_dir.name, "matched_by": "fingerprints.recon_params_sha256"})
                    break

    manifest = {
        "archived_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "old_config_sha256": old_config_hash,
        "current_config_sha256": current_config_hash,
        "old_config_snapshot_available": snapshot_available,
        "params_sha256": params_hash,
        "chosen": meta.get("chosen"),
        "files": files,
        "baseline_runs": linked,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dir": str(dest.relative_to(Path(ROOT))), "params_sha256": params_hash,
            "old_config_sha256": old_config_hash, "old_config_snapshot_available": snapshot_available}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    rc = cfg["reconstructor"]
    out_dir = ROOT / cfg["output_root"] / "recon_fit"
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"已存在 {out_dir}；如需重跑请加 --force", file=sys.stderr)
        return 1

    config_hash_frozen = qe_io.sha256_file_normalized(ROOT / args.config)
    data_ok, data_message, data_fingerprint = registry.verify_data_artifacts(ROOT / cfg["processed_dir"])
    if not data_ok:
        print(f"数据产物校验失败：{data_message}\n请先重跑 scripts/data_processing/02_build_dataset.py。", file=sys.stderr)
        return 1
    data_meta = json.loads((ROOT / cfg["processed_dir"] / "dataset_meta.json").read_text(encoding="utf-8"))
    data_config_sha256 = data_meta.get("config_sha256")

    t_overall = time.time()
    archived = archive_previous(out_dir, ROOT / args.config, ROOT / cfg["output_root"])
    if archived:
        print(f"已归档旧参数：{archived['dir']}")

    t_prep = time.time()
    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    load_seconds = time.time() - t_prep
    t_init = time.time()
    climo_table = build_climatology(ds.values, ds.valid_mask, ds.timestamps, ds.split_range("train"))
    cache = {"val": {
        "climatology": climatology_series(climo_table, ds.timestamps[ds.split.val]),
        "initial_last": last_valid_before(ds, ds.split.val.start),
    }}
    init_seconds = time.time() - t_init

    val_steps = ds.split.val.stop - ds.split.val.start
    k = budget_size(rc["fit_budget_fraction"], ds.n_nodes)
    scan_seeds = [int(s) for s in rc["fit_seeds"]]
    refine_seeds = [int(s) for s in rc.get("refine_seeds", [])]
    refine_top = int(rc.get("refine_top", 0))
    masks = {seed: random_masks(val_steps, ds.n_nodes, k, seed) for seed in scan_seeds + refine_seeds}
    print(f"验证段 {val_steps} 步，预算 {rc['fit_budget_fraction']:.0%} → K={k}；"
          f"扫描种子 {scan_seeds}，精化种子 {refine_seeds}")

    def build(prior, alpha, beta) -> ReconConfig:
        return ReconConfig(
            alpha=float(alpha), beta=float(beta), prior=str(prior),
            ewma_rho=float(rc["ewma_rho"]), blend_gamma=float(rc.get("blend_gamma", 0.9)),
        )

    grid = []
    combo_seconds = []
    t_scan = time.time()
    all_combos = list(itertools.product(rc["prior_modes"], rc["alpha_grid"], rc["beta_grid"]))
    combos = all_combos[: args.grid_limit] if args.grid_limit > 0 else all_combos
    # 调参指标：METR-LA 历史上用未观测 MAE；PEMS-BAY 主线按协议用固定分母网络 MAE。
    tuning_metric = str(rc.get("tuning_metric", "mae"))
    if tuning_metric not in ("mae", "network_fixed_mae"):
        raise SystemExit(f"未知调参指标 {tuning_metric!r}，可选 mae / network_fixed_mae")
    for prior, alpha, beta in combos:
        t_combo = time.time()
        config = build(prior, alpha, beta)
        scores, maes, nfmaes, rmses = [], [], [], []
        for seed in scan_seeds:
            metrics = evaluate(ds, "val", config, masks[seed], cache)
            scores.append(metrics[tuning_metric])
            maes.append(metrics["mae"])
            nfmaes.append(metrics["network_fixed_mae"])
            rmses.append(metrics["rmse"])
        grid.append({
            "prior": prior, "alpha": float(alpha), "beta": float(beta),
            "score_per_seed": [round(v, 6) for v in scores],
            "score_mean": float(np.mean(scores)), "score_std": float(np.std(scores)),
            "mae_per_seed": [round(v, 6) for v in maes],
            "mae_mean": float(np.mean(maes)), "mae_std": float(np.std(maes)),
            "network_fixed_mae_per_seed": [round(v, 6) for v in nfmaes],
            "network_fixed_mae_mean": float(np.mean(nfmaes)),
            "rmse_mean": float(np.mean(rmses)),
        })
        combo_seconds.append((time.time() - t_combo, prior, float(alpha), float(beta)))

    scan_seconds = time.time() - t_scan
    grid.sort(key=lambda row: row["score_mean"])
    slowest = max(combo_seconds, key=lambda item: item[0])
    print(f"全网格 {len(grid)} 组 × {len(scan_seeds)} 种子，用时 {scan_seconds:.1f}s；"
          f"调参指标 {tuning_metric}")

    # Top-5 精化：用额外独立种子
    refined = []
    t_refine = time.time()
    if refine_seeds and refine_top > 0:
        for row in grid[:refine_top]:
            config = build(row["prior"], row["alpha"], row["beta"])
            metrics_list = [evaluate(ds, "val", config, masks[seed], cache) for seed in refine_seeds]
            scores = [m[tuning_metric] for m in metrics_list]
            refined.append({
                **row,
                "refine_score_per_seed": [round(v, 6) for v in scores],
                "refine_score_mean": float(np.mean(scores)), "refine_score_std": float(np.std(scores)),
                "refine_mae_mean": float(np.mean([m["mae"] for m in metrics_list])),
                "refine_network_fixed_mae_mean": float(np.mean([m["network_fixed_mae"] for m in metrics_list])),
            })
        refined.sort(key=lambda row: row["refine_score_mean"])
    refine_seconds = time.time() - t_refine

    scan_best = grid[0]
    final = refined[0] if refined else scan_best
    chosen = build(final["prior"], final["alpha"], final["beta"])
    final_score = final.get("refine_score_mean", final["score_mean"])
    print(f"扫描最优：prior={scan_best['prior']} α={scan_best['alpha']} β={scan_best['beta']} "
          f"{tuning_metric}={scan_best['score_mean']:.4f}")
    if refined:
        print(f"精化最优：prior={final['prior']} α={final['alpha']} β={final['beta']} "
              f"{tuning_metric}={final['refine_score_mean']:.4f}（种子 {refine_seeds}）")
    print(f"冻结参数：prior={chosen.prior} α={chosen.alpha} β={chosen.beta}，"
          f"验证 {tuning_metric}={final_score:.4f}")

    # α 敏感性：每个 α 下最优的 prior/β（用扫描的 3 种子均值）
    sensitivity = []
    for alpha in sorted({float(a) for a in rc["alpha_grid"]}):
        cand = [r for r in grid if r["alpha"] == alpha]
        if not cand:  # 检查点 B 可能只扫部分网格（--grid-limit），跳过未出现的 α
            continue
        top = min(cand, key=lambda r: r["score_mean"])
        sensitivity.append({"alpha": alpha, "best_prior": top["prior"], "best_beta": top["beta"],
                            "score_mean": top["score_mean"], "mae_mean": top["mae_mean"],
                            "network_fixed_mae_mean": top["network_fixed_mae_mean"],
                            "mae_std": top["mae_std"], "rmse_mean": top["rmse_mean"]})
    print("\nα 敏感性（每行取该 α 下最优 prior/β）：")
    print(f"  {'alpha':>7} {'prior':<14} {'beta':>5} {tuning_metric:>20} {'val MAE':>9} {'val RMSE':>9}")
    for row in sensitivity:
        print(f"  {row['alpha']:>7g} {row['best_prior']:<14} {row['best_beta']:>5} "
              f"{row['score_mean']:>20.4f} {row['mae_mean']:>9.4f} {row['rmse_mean']:>9.4f}")

    budgets = [float(b) for b in cfg["selection"]["budgets"]]
    sanity = {}
    t_sanity = time.time()
    for fraction in budgets:
        obs = random_masks(val_steps, ds.n_nodes, budget_size(fraction, ds.n_nodes), 4242)
        sanity[f"{fraction:.2f}"] = evaluate(ds, "val", chosen, obs, cache)
    sanity_seconds = time.time() - t_sanity

    # 写入前复核：扫描期间配置或数据若被改动，拒绝落盘，避免参数与输入脱钩。
    if qe_io.sha256_file_normalized(ROOT / args.config) != config_hash_frozen:
        print("扫描期间实验配置发生变化，拒绝写入参数；请重跑。", file=sys.stderr)
        return 1
    recheck_ok, recheck_message, fingerprint_now = registry.verify_data_artifacts(ROOT / cfg["processed_dir"])
    if not recheck_ok or fingerprint_now != data_fingerprint:
        print(f"扫描期间数据产物发生变化：{recheck_message}；拒绝写入参数。", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "climatology.npy", climo_table.astype(np.float32))
    payload = {
        "dataset": cfg["dataset"],
        "protocol": {
            "grid_size": len(grid),
            "grid_full_size": len(all_combos),
            "grid_complete": bool(len(grid) == len(all_combos)),
            "grid_limit": int(args.grid_limit),
            "trial": bool(args.grid_limit > 0),
            "tuning_metric": tuning_metric,
            "scan_seeds": scan_seeds,
            "refine_seeds": refine_seeds,
            "refine_top": refine_top,
        },
        "chosen": {**chosen.as_dict(), "k_fit": k,
                   "tuning_metric": tuning_metric,
                   "validation_score": final_score,
                   "validation_mae": final.get("refine_mae_mean", final["mae_mean"]),
                   "scan_best": {"prior": scan_best["prior"], "alpha": scan_best["alpha"],
                                 "beta": scan_best["beta"], "score": scan_best["score_mean"],
                                 "mae": scan_best["mae_mean"]}},
        "alpha_sensitivity": sensitivity,
        "grid_full": grid,
        "grid_top20": grid[:20],
        "refined_top": refined,
        "timing": {
            "scan_seconds": round(scan_seconds, 1),
            "refine_seconds": round(refine_seconds, 1),
            "sanity_seconds": round(sanity_seconds, 1),
            "overall_seconds": round(time.time() - t_overall, 1),
            "combos": len(grid),
            "grid_limit": int(args.grid_limit),
            "mean_seconds_per_combo": round(scan_seconds / len(grid), 2),
            "one_off_prep": {
                "data_load_seconds": round(load_seconds, 3),
                "climatology_and_initial_state_seconds": round(init_seconds, 3),
            },
            "slowest_combo": {"seconds": round(slowest[0], 2), "prior": slowest[1],
                              "alpha": slowest[2], "beta": slowest[3]},
        },
        "val_budget_sanity": sanity,
        "archived_previous": archived,
        "data_fingerprint": data_fingerprint,
        "data_config_sha256": data_config_sha256,
        "config_sha256": config_hash_frozen,
        "generated_by": "scripts/experiment1/03_fit_reconstructor.py",
    }
    (out_dir / "params.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n验证段四档体检：")
    for fraction, metrics in sanity.items():
        print(f"  {float(fraction):>4.0%}  MAE={metrics['mae']:.3f}  RMSE={metrics['rmse']:.3f}  "
              f"单元={metrics['n_cells']}")
    print(f"\n参数写入 {out_dir / 'params.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
