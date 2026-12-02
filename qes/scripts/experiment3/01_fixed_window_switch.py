"""固定时段切换参照：METR-LA 每天 00:00–05:59 强制 Top-K / 静态 Greedy，其余时间动态 Greedy。

本脚本**只用于这一固定时段**（夜间窗口、切换时刻硬编码为 00:00 开始、06:00 恢复），
以保证统计窗口、恢复时刻与输出身份一致；不提供自定义时段参数。

每条切换策略各跑一条连续轨迹：
- 夜间强制集合的观测照常把选择器 age 归零/推进，因此 06:00 恢复动态时，
  动态权重使用的是凌晨**实际读到**的观测历史（不是原动态策略的历史）；
- 重建器按同一条掩码轨迹顺序推进，切回后的误差继承凌晨观测带来的先验状态。

对照为冻结的全动态 Greedy 轨迹（实验一主线 run）。本脚本只读冻结数据与参数，
不修改实验一产物；结果写入 reports/experiment3/。输出目录名包含固定时段、
强制方式与预算子集，不同运行不会共用目录。

运行：
    python scripts/experiment3/01_fixed_window_switch.py            # Top-K + 静态，四档预算
    python scripts/experiment3/01_fixed_window_switch.py --modes topk --budgets 0.1 0.5
"""

from __future__ import annotations

import argparse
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
from qe.select import (  # noqa: E402
    budget_size,
    select_greedy_online_schedule,
    select_greedy_static,
    select_topk,
    train_variability,
)

NIGHT_START_HOUR = 0
NIGHT_END_HOUR = 6
RESUME_RULE = (
    "06:00 恢复动态 Greedy；age 由夜间实际读到的观测更新；"
    "重建器继承同一条掩码轨迹"
)
# 只允许冻结的实验一四档预算；否则 0.104 会按 22 个节点执行、却与 21 个节点的
# 冻结轨迹对照，并把目录误标成 b10。子集可以用于调试，但必须是这四个值的非重复子集。
FROZEN_BUDGETS = (0.1, 0.2, 0.3, 0.5)


def validate_budgets(requested) -> list[float]:
    """按原数值校验预算参数：非空、无重复、全部精确等于冻结四档，返回升序列表。

    不做四舍五入：``0.10001`` 不等于 ``0.1``，必须拒绝，否则会按 22 个节点
    执行却仍被标成 b10、与 21 个节点的冻结轨迹对照。
    """
    values = [float(b) for b in requested]
    if not values:
        raise ValueError("budgets 不能为空")
    if len(set(values)) != len(values):
        raise ValueError(f"budgets 有重复档位：{requested}")
    unknown = sorted(set(values) - set(FROZEN_BUDGETS))
    if unknown:
        raise ValueError(
            f"budgets 只允许冻结档位 {list(FROZEN_BUDGETS)}（按原值精确匹配，不四舍五入），"
            f"收到未登记档位 {unknown}"
        )
    return sorted(values)


def validate_configured_budgets(configured) -> list[float]:
    """配置侧守卫：必须恰好是四个互异的冻结档位。

    集合比较会放过 ``[0.1, 0.2, 0.3, 0.5, 0.5]`` 这类重复配置，因此同时检查
    项数与互异性，再检查取值集合。
    """
    values = [float(b) for b in configured]
    if len(values) != len(FROZEN_BUDGETS):
        raise ValueError(
            f"配置预算必须恰好包含冻结四档 {list(FROZEN_BUDGETS)}，"
            f"收到 {len(values)} 项：{configured}"
        )
    if len(set(values)) != len(values):
        raise ValueError(f"配置预算有重复档位：{configured}")
    unknown = sorted(set(values) - set(FROZEN_BUDGETS))
    if unknown:
        raise ValueError(f"配置预算含未登记档位 {unknown}；冻结档位为 {list(FROZEN_BUDGETS)}")
    return sorted(values)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="固定时段切换参照（Top-K / 静态 Greedy，00:00–05:59）")
    parser.add_argument("--config", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--budgets", nargs="+", type=float, default=None)
    parser.add_argument("--modes", nargs="+", choices=["topk", "static"], default=["topk", "static"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-repro-check", action="store_true", help="跳过与冻结动态轨迹的复现核对")
    return parser.parse_args(argv)


def window_mean(per_step: np.ndarray, mask: np.ndarray) -> float | None:
    values = per_step[mask]
    return float(values.mean()) if values.size else None


def window_weighted(per_step: np.ndarray, cells: np.ndarray, mask: np.ndarray) -> float | None:
    total = float(cells[mask].sum())
    if total <= 0:
        return None
    return float((per_step[mask] * cells[mask]).sum() / total)


def stats_block(per_step: np.ndarray, cells: np.ndarray, hours: np.ndarray) -> dict:
    ok = np.isfinite(per_step) & (cells > 0)
    night = ok & (hours < NIGHT_END_HOUR)
    post = ok & (hours >= NIGHT_END_HOUR)
    first_hour = ok & (hours == NIGHT_END_HOUR)
    morning = post & (hours < 12)
    return {
        "full_mae_weighted": window_weighted(per_step, cells, ok),
        "night_mae_unweighted": window_mean(per_step, night),
        "night_mae_weighted": window_weighted(per_step, cells, night),
        "night_steps": int(night.sum()),
        "post_switch_mae_weighted": window_weighted(per_step, cells, post),
        "post_switch_mae_unweighted": window_mean(per_step, post),
        "first_hour_after_switch_mae_weighted": window_weighted(per_step, cells, first_hour),
        "first_hour_after_switch_mae_unweighted": window_mean(per_step, first_hour),
        "first_hour_steps": int(first_hour.sum()),
        "morning_mae_weighted": window_weighted(per_step, cells, morning),
        "post_switch_steps": int(post.sum()),
    }


def transition_steps(hours: np.ndarray, transition_hour: int) -> np.ndarray:
    """切换小时的首步（跨日切换时上一小时回绕到 23）。"""
    prev_hour = 23 if transition_hour == 0 else transition_hour - 1
    return np.flatnonzero((hours[1:] == transition_hour) & (hours[:-1] == prev_hour)) + 1


def transition_changes(masks: np.ndarray, hours: np.ndarray, transition_hour: int) -> list[int]:
    return [
        int(np.logical_xor(masks[t], masks[t - 1]).sum())
        for t in transition_steps(hours, transition_hour)
    ]


def transition_added_removed(masks: np.ndarray, hours: np.ndarray, transition_hour: int) -> tuple[list[int], list[int]]:
    steps = transition_steps(hours, transition_hour)
    added = [int((masks[t] & ~masks[t - 1]).sum()) for t in steps]
    removed = [int((~masks[t] & masks[t - 1]).sum()) for t in steps]
    return added, removed


def cumulative_added(masks: np.ndarray) -> int:
    return int(sum(int((masks[t] & ~masks[t - 1]).sum()) for t in range(1, masks.shape[0])))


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
    ok, message, data_fp = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / cfg["processed_dir"]
    )
    if not ok:
        print(message, file=sys.stderr)
        return 1

    config_sha = qe_io.sha256_file_normalized(ROOT / args.config)
    params_sha = qe_io.sha256_file(fit_dir / "params.json")
    run_id = registry.make_run_id(data_fp, config_sha, params_sha, "full")
    baseline_dir = runs_root / "baselines" / run_id
    if not baseline_dir.is_dir():
        print(f"缺少冻结动态基线轨迹：{baseline_dir}", file=sys.stderr)
        return 1

    try:
        validate_configured_budgets(sel_cfg["budgets"])
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        budgets = validate_budgets(args.budgets if args.budgets is not None else sel_cfg["budgets"])
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    modes = sorted(set(args.modes))
    mode_tag = "+".join(modes)
    budget_tag = "-".join(f"b{int(round(f * 100)):02d}" for f in budgets)
    run_token = (
        f"switch_night_{NIGHT_START_HOUR:02d}00-{NIGHT_END_HOUR:02d}00_{mode_tag}_{budget_tag}_"
        f"{data_fp[:8]}_{config_sha[:8]}_{params_sha[:8]}"
    )
    out_dir = ROOT / "reports" / "experiment3" / run_token
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not args.force:
        print(f"已存在 {summary_path}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    climo_table = np.load(fit_dir / "climatology.npy")
    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    sl = ds.split.test
    values = ds.values[sl].astype(np.float64)
    valid = ds.valid_mask[sl]
    raw = ds.values_raw[sl]
    timestamps = ds.timestamps[sl]
    hours = np.asarray(timestamps.hour)
    steps = values.shape[0]
    clim = climatology_series(climo_table, timestamps)
    initial_last = last_valid_before(ds, sl.start)
    recon = LaplacianReconstructor(ds.laplacian_norm, chosen)
    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))

    night = (hours >= NIGHT_START_HOUR) & (hours < NIGHT_END_HOUR)
    print(
        f"测试段 {steps} 步；夜间 {NIGHT_START_HOUR:02d}:00–{NIGHT_END_HOUR - 1:02d}:59 "
        f"共 {int(night.sum())} 步；动态基线 run_id={run_id}；输出 {out_dir.name}"
    )

    # 复现核对：全 False 强制应与冻结动态 Greedy 掩码逐位一致；有差异则停止，不写任何结果。
    reproducibility = None
    if not args.no_repro_check:
        t_rep = time.perf_counter()
        rep = select_greedy_online_schedule(
            ds.laplacian_norm, chosen.alpha, chosen.beta, budget_size(0.1, ds.n_nodes),
            values, valid, variability, forced=None, gamma=chosen.blend_gamma,
        )
        frozen_b10 = np.load(baseline_dir / "b10_greedy.npz", allow_pickle=True)
        differ = int(np.logical_xor(rep.masks, frozen_b10["masks"]).sum())
        reproducibility = {
            "scope": "10% 档（b10）的动态 Greedy 选点掩码（masks）",
            "checked_budget": 0.1,
            "differing_cells": differ,
            "masks_equal": differ == 0,
            "seconds": round(time.perf_counter() - t_rep, 2),
        }
        print(f"复现核对（b10 空强制 vs 冻结动态，仅选点掩码）：差异单元 {differ}；{reproducibility['seconds']} s")
        if differ != 0:
            print("复现核对失败：动态贪心掩码与冻结轨迹不一致，停止运行，未写入任何结果。", file=sys.stderr)
            return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    print(
        f"\n{'预算':>5} {'切换':>8} {'全段MAE':>9} {'切换/动态':>10} {'夜间MAE':>9} {'切换/动态':>10} "
        f"{'06-07误差增量':>13} {'全天切回增量':>12} {'06:00新增(切换/动态)':>20}"
    )
    for fraction in budgets:
        k = budget_size(fraction, ds.n_nodes)
        topk_set = select_topk(variability, k, 1).masks[0]
        static_set = select_greedy_static(ds.laplacian_norm, chosen.alpha, chosen.beta, k, 1).masks[0]
        fixed_sets = {"topk": topk_set, "static": static_set}

        frozen = np.load(baseline_dir / f"b{int(round(fraction * 100)):02d}_greedy.npz", allow_pickle=True)
        base_p = frozen["per_step_network_fixed_mae"].astype(np.float64)
        base_c = frozen["per_step_valid_cells"].astype(np.float64)
        base_stats = stats_block(base_p, base_c, hours)
        base_end_changes = transition_changes(frozen["masks"], hours, NIGHT_END_HOUR)
        base_start_changes = transition_changes(frozen["masks"], hours, NIGHT_START_HOUR)
        base_end_added, base_end_removed = transition_added_removed(frozen["masks"], hours, NIGHT_END_HOUR)
        base_cum_added = cumulative_added(frozen["masks"])

        for mode in modes:
            fixed = fixed_sets[mode]
            forced = np.zeros((steps, ds.n_nodes), dtype=bool)
            forced[night] = fixed
            t_sel = time.perf_counter()
            selection = select_greedy_online_schedule(
                ds.laplacian_norm, chosen.alpha, chosen.beta, k, values, valid, variability,
                forced=forced, gamma=chosen.blend_gamma, record_timings=True,
            )
            select_seconds = time.perf_counter() - t_sel
            t_recon = time.perf_counter()
            est = recon.trajectory(
                values, valid, selection.masks, climatology=clim, initial_last=initial_last
            ).estimates
            metrics = trajectory_metrics(est, raw, valid, selection.masks, ds.scaler)
            recon_metrics_seconds = time.perf_counter() - t_recon
            per_step = metrics.per_step_network_fixed_mae.astype(np.float64)
            cells = metrics.per_step_valid_cells.astype(np.float64)
            block = stats_block(per_step, cells, hours)
            end_changes = transition_changes(selection.masks, hours, NIGHT_END_HOUR)
            start_changes = transition_changes(selection.masks, hours, NIGHT_START_HOUR)
            end_added, end_removed = transition_added_removed(selection.masks, hours, NIGHT_END_HOUR)
            cum_added = cumulative_added(selection.masks)
            day = hours >= NIGHT_END_HOUR
            day_mask_diff = float((selection.masks[day] != frozen["masks"][day]).any(axis=1).mean())

            key = f"b{int(round(fraction * 100)):02d}_{mode}"
            results[key] = {
                "budget": fraction,
                "k": int(k),
                "mode": mode,
                "fixed_set": [int(i) for i in np.flatnonzero(fixed)],
                "switch": {
                    **block,
                    "boundary_0600_changes_mean": float(np.mean(end_changes)) if end_changes else None,
                    "boundary_0600_changes_max": int(max(end_changes)) if end_changes else None,
                    "boundary_0600_changes_per_day": end_changes,
                    "boundary_0600_added_mean": float(np.mean(end_added)) if end_added else None,
                    "boundary_0600_removed_mean": float(np.mean(end_removed)) if end_removed else None,
                    "boundary_0000_changes_mean": float(np.mean(start_changes)) if start_changes else None,
                    "cumulative_added_nodes": cum_added,
                    "cumulative_added_ratio_vs_dynamic": (cum_added / base_cum_added - 1.0),
                    "post_switch_steps_changed_vs_dynamic_share": day_mask_diff,
                    "selection_seconds": round(select_seconds, 3),
                    "recon_metrics_seconds": round(recon_metrics_seconds, 3),
                    "per_step_ms_mean": round(float(np.mean(selection.meta["per_step_seconds"]) * 1e3), 4),
                    "per_step_ms_p95": round(float(np.percentile(selection.meta["per_step_seconds"], 95) * 1e3), 4),
                    "per_step_ms_max": round(float(np.max(selection.meta["per_step_seconds"]) * 1e3), 4),
                },
                "baseline_dynamic": {
                    **base_stats,
                    "boundary_0600_changes_mean": float(np.mean(base_end_changes)) if base_end_changes else None,
                    "boundary_0600_changes_max": int(max(base_end_changes)) if base_end_changes else None,
                    "boundary_0600_changes_per_day": base_end_changes,
                    "boundary_0600_added_mean": float(np.mean(base_end_added)) if base_end_added else None,
                    "boundary_0600_removed_mean": float(np.mean(base_end_removed)) if base_end_removed else None,
                    "boundary_0000_changes_mean": float(np.mean(base_start_changes)) if base_start_changes else None,
                    "cumulative_added_nodes": base_cum_added,
                },
                "deltas": {
                    "full_mae": block["full_mae_weighted"] - base_stats["full_mae_weighted"],
                    "night_mae": block["night_mae_unweighted"] - base_stats["night_mae_unweighted"],
                    "post_switch_mae_weighted": block["post_switch_mae_weighted"] - base_stats["post_switch_mae_weighted"],
                    "post_switch_mae_unweighted": block["post_switch_mae_unweighted"] - base_stats["post_switch_mae_unweighted"],
                    "first_hour_mae_weighted": (
                        block["first_hour_after_switch_mae_weighted"]
                        - base_stats["first_hour_after_switch_mae_weighted"]
                    ),
                    "first_hour_mae_unweighted": (
                        block["first_hour_after_switch_mae_unweighted"]
                        - base_stats["first_hour_after_switch_mae_unweighted"]
                    ),
                },
            }
            np.savez_compressed(
                out_dir / f"{key}.npz",
                masks=selection.masks,
                per_step_network_fixed_mae=per_step.astype(np.float32),
                per_step_valid_cells=cells.astype(np.int32),
            )
            print(
                f"{fraction:>5.0%} {mode:>8} "
                f"{block['full_mae_weighted']:>9.4f} {base_stats['full_mae_weighted']:>10.4f} "
                f"{block['night_mae_unweighted']:>9.4f} {base_stats['night_mae_unweighted']:>10.4f} "
                f"{results[key]['deltas']['first_hour_mae_weighted']:>+13.4f} "
                f"{results[key]['deltas']['post_switch_mae_weighted']:>+12.4f} "
                f"{np.mean(end_added) if end_added else float('nan'):>9.1f}/{np.mean(base_end_added) if base_end_added else float('nan'):<6.1f}"
            )

    payload = {
        "experiment": "exp3_fixed_window_switch",
        "status": "read_only_reference_run",
        "dataset": cfg["dataset"],
        "schedule": {
            "night_start_hour": NIGHT_START_HOUR,
            "night_end_hour": NIGHT_END_HOUR,
            "night_steps": int(night.sum()),
            "forced_modes": modes,
            "budgets": budgets,
            "resume_rule": RESUME_RULE,
            "scope_note": "固定时段参照；时段由对已有结果的观察选定，不是在线验证的策略",
        },
        "baseline": {"run_id": run_id, "dir": str(baseline_dir.relative_to(Path(ROOT)))},
        "identity": {
            "data_fingerprint": data_fp,
            "config_sha256": config_sha,
            "params_sha256": params_sha,
            "config_path": args.config,
            "script_sha256": qe_io.sha256_file_normalized(Path(__file__)),
            "select_py_sha256": qe_io.sha256_file_normalized(ROOT / "src/qe/select.py"),
            "recon_py_sha256": qe_io.sha256_file_normalized(ROOT / "src/qe/recon.py"),
            "metrics_py_sha256": qe_io.sha256_file_normalized(ROOT / "src/qe/metrics.py"),
        },
        "reconstructor": chosen.as_dict(),
        "reproducibility": reproducibility,
        "results": results,
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {summary_path.relative_to(Path(ROOT))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
