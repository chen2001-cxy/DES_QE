"""四种选择基线 × 四档观测预算，在测试段上跑完并汇总。

运行：
    python scripts/experiment1/04_run_baselines.py
    python scripts/experiment1/04_run_baselines.py --budgets 0.1 0.5   # 只跑部分预算（调试）

所有方法共用 03 号脚本冻结的同一个重建器；测试段只在这里被评价，不参与任何拟合。

阅读提示
--------
输入数据 + params.json → 输出 runs/baselines/<run_id>/（52 npz + 52 json）与 reports/04_*。
运行前三道校验：配置哈希、数据指纹、覆盖保护（--force）。
每次运行：选择器给 mask → trajectory 重建 → 反标准化 → 逐时刻指标。
"""

from __future__ import annotations

import argparse
import csv
import re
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
from qe.metrics import trajectory_metrics  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, climatology_series  # noqa: E402
from qe.splits import inverse_scaler  # noqa: E402
from qe.select import (  # noqa: E402
    budget_size,
    select_greedy_online,
    select_greedy_static,
    select_random,
    select_topk,
    train_variability,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行选择基线")
    parser.add_argument("--config", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--budgets", nargs="+", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--run-id", default=None, help="自定义运行目录名（默认由配置/参数哈希生成）")
    parser.add_argument(
        "--allow-trial-params",
        action="store_true",
        help="允许使用试跑（网格不完整）的重建参数；结果会标记 trial_params",
    )
    return parser.parse_args(argv)


def human(fraction: float) -> str:
    return f"b{int(round(fraction * 100)):02d}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    sel_cfg = cfg["selection"]

    runs_root = ROOT / cfg["output_root"]
    fit_dir = runs_root / "recon_fit"
    if not (fit_dir / "params.json").is_file():
        print("缺少重建器参数，请先运行 scripts/experiment1/03_fit_reconstructor.py", file=sys.stderr)
        return 1

    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    allowed = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    chosen = ReconConfig(**{key: value for key, value in params["chosen"].items() if key in allowed})
    ok, message = registry.verify_config_hash(params.get("config_sha256"), ROOT / args.config)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    # 试跑参数防误用：网格不完整时默认拒绝，显式放行才继续，并在结果里留标记。
    trial_params = registry.params_are_trial(params)
    if trial_params and not args.allow_trial_params:
        print(
            "重建参数来自不完整网格（试跑）；请先跑 03 全网格，"
            "或用 --allow-trial-params 显式放行并接受 trial_params 标记。",
            file=sys.stderr,
        )
        return 1
    climo_table = np.load(fit_dir / "climatology.npy")
    print(
        f"冻结重建器：prior={chosen.prior} alpha={chosen.alpha} beta={chosen.beta} "
        f"（03 号脚本在验证集选定）"
    )

    t_prep = time.perf_counter()
    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    load_seconds = time.perf_counter() - t_prep
    sl = ds.split.test
    test_steps = sl.stop - sl.start
    values = ds.values[sl].astype(np.float64)
    valid = ds.valid_mask[sl]
    raw = ds.values_raw[sl]
    timestamps = ds.timestamps[sl]
    t_init = time.perf_counter()
    clim = climatology_series(climo_table, timestamps)
    initial_last = last_valid_before(ds, sl.start)
    init_seconds = time.perf_counter() - t_init

    recon = LaplacianReconstructor(ds.laplacian_norm, chosen)

    budgets = args.budgets if args.budgets else [float(b) for b in sel_cfg["budgets"]]
    configured = sorted({round(float(b), 4) for b in sel_cfg["budgets"]})
    chosen_budgets = sorted({round(float(b), 4) for b in budgets})
    partial = chosen_budgets != configured
    tag = registry.summary_tag(budgets, sel_cfg["budgets"]).lstrip("_") or "full"
    suffix = "" if tag == "full" else f"_{tag}"

    stem = "04_baselines" if cfg["dataset"] == "metr-la" else f"04_baselines_{str(cfg['dataset']).replace('-', '_')}"
    summary_json_path = ROOT / "reports" / f"{stem}{suffix}_summary.json"
    summary_csv_path = ROOT / "reports" / f"{stem}{suffix}_summary.csv"
    if summary_json_path.exists() and not args.force:
        print(f"已存在 {summary_json_path.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    params_hash = qe_io.sha256_file(fit_dir / "params.json")
    data_ok, data_message, data_hash = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / cfg["processed_dir"]
    )
    if not data_ok:
        print(f"数据一致性校验失败：{data_message}\n请先重跑 scripts/experiment1/03_fit_reconstructor.py。", file=sys.stderr)
        return 1
    run_id = args.run_id or registry.make_run_id(
        data_hash, qe_io.sha256_file_normalized(ROOT / args.config), params_hash, tag
    )
    out_dir = runs_root / "baselines" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    data_meta = json.loads((ROOT / cfg["processed_dir"] / "dataset_meta.json").read_text(encoding="utf-8"))
    fingerprints = {
        "data_config_sha256": data_meta.get("config_sha256"),
        "data_fingerprint": data_hash,
        "data_split_mode": data_meta.get("split_mode"),
        "data_scaler_mode": data_meta.get("scaler_mode"),
        "experiment_config_sha256": qe_io.sha256_file_normalized(ROOT / args.config),
        "recon_params_sha256": qe_io.sha256_file(fit_dir / "params.json"),
    }
    methods = list(sel_cfg["methods"])
    seeds = [int(s) for s in sel_cfg["random_seeds"]]
    train_steps = ds.split_range("train")

    # 参考：完全不观测（只走先验），用于算"相对提升"，不作为可部署方法。
    t0 = time.time()
    prior_only = recon.trajectory(
        values, valid, np.zeros_like(valid), climatology=clim, initial_last=initial_last
    ).estimates
    prior_metrics = trajectory_metrics(prior_only, raw, valid, np.zeros_like(valid), ds.scaler).as_dict()
    prior_seconds = time.time() - t0
    print(f"参考（不观测）MAE={prior_metrics['mae']:.3f}，用时 {prior_seconds:.1f}s")

    greedy_opts = registry.greedy_options(sel_cfg)

    rows: list[dict] = []
    variability_by_budget: dict[str, float] = {}
    for fraction in budgets:
        k = budget_size(fraction, ds.n_nodes)
        print(f"\n=== 预算 {fraction:.0%} → K={k} ===")

        jobs: list[tuple[str, int, object]] = []
        timings: dict[tuple[str, int], float] = {}

        def add(method: str, seed: int, build) -> None:
            """构造选择轨迹并记录该方法的耗时（秒）。"""
            t_sel = time.time()
            selection = build()
            timings[(method, seed)] = time.time() - t_sel
            jobs.append((method, seed, selection))

        use_variability = any(name in methods for name in ("topk", "greedy"))
        variability = None
        variability_seconds = 0.0
        if use_variability:
            t_var = time.perf_counter()
            variability = train_variability(ds.values, ds.valid_mask, train_steps)
            variability_seconds = time.perf_counter() - t_var
            variability_by_budget[f"{fraction:.2f}"] = round(variability_seconds, 4)

        if "random" in methods:
            for seed in seeds:
                add("random", seed, lambda s=seed: select_random(test_steps, ds.n_nodes, k, s))
        if "topk" in methods:
            add("topk", -1, lambda v=variability: select_topk(v, k, test_steps))
        if "greedy_static" in methods:
            add(
                "greedy_static",
                -1,
                lambda: select_greedy_static(ds.laplacian_norm, chosen.alpha, chosen.beta, k, test_steps),
            )
        if "greedy" in methods:
            add(
                "greedy",
                -1,
                lambda v=variability: select_greedy_online(
                    ds.laplacian_norm,
                    chosen.alpha,
                    chosen.beta,
                    k,
                    values,
                    valid,
                    v,
                    gamma=chosen.blend_gamma,
                    record_timings=True,
                    **greedy_opts,
                ),
            )

        for method, seed, selection in jobs:
            t_recon = time.perf_counter()
            est = recon.trajectory(
                values, valid, selection.masks, climatology=clim, initial_last=initial_last
            ).estimates
            recon_seconds = time.perf_counter() - t_recon
            t_metrics = time.perf_counter()
            metrics = trajectory_metrics(est, raw, valid, selection.masks, ds.scaler)
            metrics_seconds = time.perf_counter() - t_metrics
            raw_est = inverse_scaler(est, ds.scaler)
            err = np.abs(raw_est - raw)
            sel = selection.masks
            sel_total = int(sel.sum())
            sel_valid = int((sel & valid).sum())
            sel_missing = sel_total - sel_valid
            # 固定分母任务误差：已观测的有效单元误差记 0，只累计未观测的有效单元。
            miss = valid & ~sel
            task_error = np.where(miss, err, 0.0)
            task_total = float(task_error.sum())
            task_gt50 = float(task_error[valid & (raw > 50)].sum())
            task_gt100 = float(task_error[valid & (raw > 100)].sum())
            zero_idx = np.flatnonzero(~valid.any(axis=0))
            zero_sel = int(sel[:, zero_idx].sum())
            consistency_delta = abs(task_total / max(int(valid.sum()), 1) - metrics.network_fixed_mae)
            assert consistency_delta < 1e-5, f"任务误差与固定分母 MAE 不一致：{consistency_delta}"
            tag = f"{human(fraction)}_{method}" + (f"_s{seed}" if seed >= 0 else "")
            t_save = time.perf_counter()
            np.savez_compressed(
                out_dir / f"{tag}.npz",
                masks=selection.masks,
                per_step_mae=metrics.per_step_mae.astype(np.float32),
                per_step_rmse=metrics.per_step_rmse.astype(np.float32),
                per_step_cells=metrics.per_step_cells.astype(np.int32),
                per_node_cells=metrics.per_node_cells.astype(np.int32),
                per_step_network_fixed_mae=metrics.per_step_network_fixed_mae.astype(np.float32),
                per_step_valid_cells=metrics.per_step_valid_cells.astype(np.int32),
                task_abs_error=task_error.astype(np.float32),
                selection_total=np.array([sel_total], dtype=np.int64),
                selection_valid=np.array([sel_valid], dtype=np.int64),
                selection_missing=np.array([sel_missing], dtype=np.int64),
                task_error_total=np.array([task_total], dtype=np.float64),
                task_error_gt50=np.array([task_gt50], dtype=np.float64),
                task_error_gt100=np.array([task_gt100], dtype=np.float64),
            )
            save_seconds = time.perf_counter() - t_save
            row = {
                "run_id": run_id,
                "run_file": f"{tag}.npz",
                "budget": round(float(fraction), 4),
                "k": int(k),
                "method": method,
                "seed": int(seed),
                "mae": round(metrics.mae, 6),
                "rmse": round(metrics.rmse, 6),
                "network_fixed_mae": round(metrics.network_fixed_mae, 6),
                "network_smoothed_mae": round(metrics.network_smoothed_mae, 6),
                "n_cells": int(metrics.n_cells),
                "steps_with_cells": int(metrics.steps_with_cells),
                "per_node_min": int(metrics.per_node_min),
                "per_node_median": int(metrics.per_node_median),
                "per_node_nonzero_min": int(metrics.per_node_nonzero_min),
                "zero_eval_nodes": int(metrics.zero_eval_nodes),
                "full_outage_steps": int(metrics.full_outage_steps),
                "full_outage_rate": round(float(metrics.full_outage_rate), 6),
                "switch_rate": round(selection.switch_rate(), 6),
                "replacement_ratio": round(selection.replacement_ratio(), 6),
                # 计时拆分：seconds 仅为重建+指标，不再混入写盘；选点与一次性准备单列。
                "seconds": round(recon_seconds + metrics_seconds, 2),
                "recon_seconds": round(recon_seconds, 3),
                "metrics_seconds": round(metrics_seconds, 3),
                "save_seconds": round(save_seconds, 3),
                "selection_seconds": round(timings[(method, seed)], 3),
                "variability_seconds": (
                    round(variability_seconds, 3) if method in ("topk", "greedy") else None
                ),
                "prior_only_mae": prior_metrics["mae"],
                "improvement": round(1.0 - metrics.mae / prior_metrics["mae"], 6),
                "selected_total": sel_total,
                "selected_valid": sel_valid,
                "selected_missing": sel_missing,
                "observation_success_rate": round(sel_valid / sel_total, 6) if sel_total else None,
                "zero_eval_node_ids": [int(ds.node_ids[i]) for i in zero_idx],
                "zero_eval_node_selections": zero_sel,
                "task_error_total": round(task_total, 6),
                "task_error_gt50_share": round(task_gt50 / task_total, 6) if task_total else None,
                "task_error_gt100_share": round(task_gt100 / task_total, 6) if task_total else None,
                "task_error_consistency_delta": consistency_delta,
                # 逐步选点耗时（仅 greedy 记录）；其余方法为 None，保证 CSV 列一致。
                "per_step_ms_mean": None,
                "per_step_ms_median": None,
                "per_step_ms_p95": None,
                "per_step_ms_max": None,
            }
            step_seconds = selection.meta.get("per_step_seconds")
            if step_seconds:
                ms = np.asarray(step_seconds, dtype=np.float64) * 1e3
                row.update(
                    per_step_ms_mean=round(float(ms.mean()), 4),
                    per_step_ms_median=round(float(np.median(ms)), 4),
                    per_step_ms_p95=round(float(np.percentile(ms, 95)), 4),
                    per_step_ms_max=round(float(ms.max()), 4),
                )
            with open(out_dir / f"{tag}.json", "w", encoding="utf-8") as handle:
                json.dump(
                    {"row": row, "meta": selection.meta, "test_steps": int(test_steps), "fingerprints": fingerprints},
                    handle,
                    ensure_ascii=False,
                    indent=2,
                )
            rows.append(row)
            print(
                f"  {method:<16} seed={seed:>2}  MAE={row['mae']:.3f}  RMSE={row['rmse']:.3f}  "
                f"全网络={row['network_fixed_mae']:.3f}  替换比={row['replacement_ratio']:.3f}  "
                f"选择={row['selection_seconds']:.1f}s 重建={row['recon_seconds']:.1f}s "
                f"指标={row['metrics_seconds']:.1f}s"
            )

    summary_json = {
        "dataset": cfg["dataset"],
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "budgets_run": [round(float(b), 4) for b in budgets],
        "partial": bool(partial),
        "run_id": run_id,
        "run_dir": str(out_dir),
        "per_run_files": [
            {
                "file": name,
                "sha256": qe_io.sha256_artifact(out_dir / name),
                "bytes": int((out_dir / name).stat().st_size),
            }
            for name in sorted(
                {row["run_file"] for row in rows} | {row["run_file"].replace(".npz", ".json") for row in rows}
            )
        ],
        "fingerprints": fingerprints,
        "reconstructor": chosen.as_dict(),
        "prior_only": prior_metrics,
        "split": {"test": [sl.start, sl.stop], "test_start": str(timestamps[0]), "test_end": str(timestamps[-1])},
        "timings": {
            "data_load_seconds": round(load_seconds, 3),
            "climatology_and_initial_state_seconds": round(init_seconds, 3),
            "prior_only_seconds": round(prior_seconds, 3),
            "training_variability_seconds_by_budget": variability_by_budget,
            "selection_scope": {
                "random": "整段随机掩码生成",
                "topk": "静态排序 + 掩码展开",
                "greedy_static": "先验协方差 A-最优一次性预计算",
                "greedy": "逐时刻评分 + K 步搜索 + 状态更新（含逐时刻分布）",
            },
        },
        "trial_params": trial_params,
        "rows": rows,
    }
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(summary_json, handle, ensure_ascii=False, indent=2)

    with open(summary_csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 终端聚合表：random 给出种子均值±标准差。
    unit_label = {"metr-la": "km/h", "pems-bay": "原始速度单位（待核验）", "intel-lab": "°C"}.get(cfg["dataset"], "原始速度单位（待核验）")
    print(f"\n=== 汇总（未观测节点 MAE / {unit_label}，越低越好）===")
    header = f"{'预算':<6}" + "".join(f"{m:>18}" for m in methods)
    print(header)
    for fraction in budgets:
        cells = []
        for method in methods:
            subset = [r for r in rows if r["budget"] == round(float(fraction), 4) and r["method"] == method]
            vals = [r["mae"] for r in subset]
            cells.append(f"{np.mean(vals):.3f}±{np.std(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}")
        print(f"{fraction:>5.0%} " + "".join(f"{c:>18}" for c in cells))
    print(f"\n汇总写入 {summary_csv_path.name} 与 {summary_json_path.name}；逐次轨迹在 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
