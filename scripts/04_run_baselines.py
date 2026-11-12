"""四种选择基线 × 四档观测预算，在测试段上跑完并汇总。

运行：
    python scripts/04_run_baselines.py
    python scripts/04_run_baselines.py --budgets 0.1 0.5   # 只跑部分预算（调试）

所有方法共用 03 号脚本冻结的同一个重建器；测试段只在这里被评价，不参与任何拟合。
"""

from __future__ import annotations

import argparse
import csv
import re
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from qe import io as qe_io  # noqa: E402
from qe import registry  # noqa: E402
from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.metrics import trajectory_metrics  # noqa: E402
from qe.recon import LaplacianReconstructor, ReconConfig, climatology_series  # noqa: E402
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
        "--greedy-variability", choices=["fixed", "raw", "interval_normalized"], default=None,
        help="覆盖配置里的贪心变异性口径（raw 用于独立消融分支）",
    )
    parser.add_argument("--branch", default="", help="分支标签，例如 rawablation；会进入 run_id 与汇总名")
    return parser.parse_args(argv)


def human(fraction: float) -> str:
    return f"b{int(round(fraction * 100)):02d}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    sel_cfg = cfg["selection"]

    configured_variability = str(sel_cfg.get("greedy_variability", "fixed"))
    branch_name = args.branch.strip()
    if args.greedy_variability and args.greedy_variability != configured_variability and not branch_name:
        print(
            "覆盖贪心变异性口径时必须提供 --branch（例如 rawablation），"
            "否则会写入主线目录并覆盖 fixed 产物。",
            file=sys.stderr,
        )
        return 1
    if branch_name and not re.fullmatch(r"[A-Za-z0-9_-]+", branch_name):
        print("--branch 只允许字母、数字、下划线和连字符。", file=sys.stderr)
        return 1
    runs_root = ROOT / cfg["output_root"]
    fit_dir = runs_root / "recon_fit"
    if not (fit_dir / "params.json").is_file():
        print("缺少重建器参数，请先运行 scripts/03_fit_reconstructor.py", file=sys.stderr)
        return 1

    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    allowed = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    chosen = ReconConfig(**{key: value for key, value in params["chosen"].items() if key in allowed})
    ok, message = registry.verify_config_hash(params.get("config_sha256"), ROOT / args.config)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    climo_table = np.load(fit_dir / "climatology.npy")
    print(
        f"冻结重建器：prior={chosen.prior} alpha={chosen.alpha} beta={chosen.beta} "
        f"（03 号脚本在验证集选定）"
    )

    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    sl = ds.split.test
    test_steps = sl.stop - sl.start
    values = ds.values[sl].astype(np.float64)
    valid = ds.valid_mask[sl]
    raw = ds.values_raw[sl]
    timestamps = ds.timestamps[sl]
    clim = climatology_series(climo_table, timestamps)
    initial_last = last_valid_before(ds, sl.start)

    recon = LaplacianReconstructor(ds.laplacian_norm, chosen)

    budgets = args.budgets if args.budgets else [float(b) for b in sel_cfg["budgets"]]
    configured = sorted({round(float(b), 4) for b in sel_cfg["budgets"]})
    chosen_budgets = sorted({round(float(b), 4) for b in budgets})
    partial = chosen_budgets != configured
    branch = branch_name
    base_tag = registry.summary_tag(budgets, sel_cfg["budgets"]).lstrip("_") or "full"
    tag = f"{base_tag}_{branch}" if branch else base_tag
    if branch:
        suffix = f"_{branch}"
    else:
        suffix = "" if base_tag == "full" else f"_{base_tag}"

    summary_json_path = ROOT / "reports" / f"04_baselines{suffix}_summary.json"
    summary_csv_path = ROOT / "reports" / f"04_baselines{suffix}_summary.csv"
    if summary_json_path.exists() and not args.force:
        print(f"已存在 {summary_json_path.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    params_hash = qe_io.sha256_file(fit_dir / "params.json")
    data_ok, data_message, data_hash = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / cfg["processed_dir"]
    )
    if not data_ok:
        print(f"数据一致性校验失败：{data_message}\n请先重跑 scripts/03_fit_reconstructor.py。", file=sys.stderr)
        return 1
    run_id = args.run_id or registry.make_run_id(
        data_hash, qe_io.sha256_file(ROOT / args.config), params_hash, tag
    )
    out_dir = runs_root / "baselines" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    data_meta = json.loads((ROOT / cfg["processed_dir"] / "dataset_meta.json").read_text(encoding="utf-8"))
    fingerprints = {
        "data_config_sha256": data_meta.get("config_sha256"),
        "data_fingerprint": data_hash,
        "data_split_mode": data_meta.get("split_mode"),
        "data_scaler_mode": data_meta.get("scaler_mode"),
        "experiment_config_sha256": qe_io.sha256_file(ROOT / args.config),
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
    print(f"参考（不观测）MAE={prior_metrics['mae']:.3f}，用时 {time.time() - t0:.1f}s")

    greedy_opts = registry.greedy_options(sel_cfg)
    if args.greedy_variability:
        greedy_opts["variability_mode"] = args.greedy_variability

    rows: list[dict] = []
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

        if "random" in methods:
            for seed in seeds:
                add("random", seed, lambda s=seed: select_random(test_steps, ds.n_nodes, k, s))
        if "topk" in methods:
            scores = train_variability(ds.values, ds.valid_mask, train_steps)
            add("topk", -1, lambda: select_topk(scores, k, test_steps))
        if "greedy_static" in methods:
            add(
                "greedy_static",
                -1,
                lambda: select_greedy_static(ds.laplacian_norm, chosen.alpha, chosen.beta, k, test_steps),
            )
        if "greedy" in methods:
            variability = train_variability(ds.values, ds.valid_mask, train_steps)
            add(
                "greedy",
                -1,
                lambda: select_greedy_online(
                    ds.laplacian_norm,
                    chosen.alpha,
                    chosen.beta,
                    k,
                    values,
                    valid,
                    variability,
                    gamma=chosen.blend_gamma,
                    **greedy_opts,
                ),
            )

        for method, seed, selection in jobs:
            t0 = time.time()
            est = recon.trajectory(
                values, valid, selection.masks, climatology=clim, initial_last=initial_last
            ).estimates
            metrics = trajectory_metrics(est, raw, valid, selection.masks, ds.scaler)
            seconds = time.time() - t0
            tag = f"{human(fraction)}_{method}" + (f"_s{seed}" if seed >= 0 else "")
            np.savez_compressed(
                out_dir / f"{tag}.npz",
                masks=selection.masks,
                per_step_mae=metrics.per_step_mae.astype(np.float32),
                per_step_rmse=metrics.per_step_rmse.astype(np.float32),
                per_step_cells=metrics.per_step_cells.astype(np.int32),
                per_node_cells=metrics.per_node_cells.astype(np.int32),
                per_step_network_fixed_mae=metrics.per_step_network_fixed_mae.astype(np.float32),
                per_step_valid_cells=metrics.per_step_valid_cells.astype(np.int32),
            )
            row = {
                "run_id": run_id,
                "run_file": f"{tag}.npz",
                "greedy_variability": greedy_opts["variability_mode"] if method == "greedy" else None,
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
                "seconds": round(seconds, 2),
                "selection_seconds": round(timings[(method, seed)], 2),
                "prior_only_mae": prior_metrics["mae"],
                "improvement": round(1.0 - metrics.mae / prior_metrics["mae"], 6),
            }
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
                f"选择={row['selection_seconds']:.1f}s 重建={seconds:.1f}s"
            )

    summary_json = {
        "dataset": cfg["dataset"],
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "budgets_run": [round(float(b), 4) for b in budgets],
        "partial": bool(partial),
        "run_id": run_id,
        "branch": branch or "main",
        "greedy_variability": greedy_opts["variability_mode"] if "greedy" in methods else None,
        "run_dir": str(out_dir),
        "per_run_files": [
            {
                "file": name,
                "sha256": qe_io.sha256_file(out_dir / name),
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
        "rows": rows,
    }
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(summary_json, handle, ensure_ascii=False, indent=2)

    with open(summary_csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 终端聚合表：random 给出种子均值±标准差。
    print("\n=== 汇总（未观测节点 MAE / km/h，越低越好）===")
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
