"""配对自然日块 Bootstrap（中心化检验版）。

对应 GPT 14：
- p 值改为**中心化**配对日块 Bootstrap（不把普通 bootstrap 的跨零比例当 p 值）；
- Holm 使用未舍入 p 值；
- 运行前核对产物清单（存在/字节/sha256）与结构（预算、种子、整日数、分母一致）；
- 点估计与主汇总程序化比对，不一致拒绝写结果；
- 结果按 run_id 版本化，默认拒绝覆盖。

2026-11-16 勘误：日块重采样此前用 `indices @ daily`，把日期编号当成抽中次数；
现改为按索引取每日分子/分母再求和（`qe.stats.resample_day_blocks`），并加手算测试。
旧结果（`06_bootstrap_stats_*`、`06_bootstrap_stats_pems_bay_*` 无 `_bootstrap_fixed` 后缀者）
的 CI 与 p 值不再代表正确口径，保留作溯源，不覆盖。

阅读提示
--------
输入 reports/04 汇总与 runs 里的逐次产物 → 输出版本化 reports/06_*_<run_id>.json。
先校验 104 个产物的 sha256，再按自然日重采样 10000 次，中心化双侧 p 值 + Holm；
写结果前与汇总点估计自校验（容差 1e-6），不一致直接退出。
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

from qe.io import sha256_file  # noqa: E402
from qe.stats import holm, resample_day_blocks  # noqa: E402

B = 10000
RNG_SEED = 20261112
STEPS_PER_DAY = 288
EXPECTED_BUDGETS = (0.1, 0.2, 0.3, 0.5)
EXPECTED_DAYS = {"metr-la": 24, "pems-bay": 37, "intel-lab": 6}
SUMMARY_FILES = {
    "metr-la": "04_baselines_summary.json",
    "pems-bay": "04_baselines_pems_bay_summary.json",
    "intel-lab": "04_baselines_intel_lab_summary.json",
}
BASELINES = ("random", "topk", "greedy_static")
TARGET = "greedy"
TOL = 1e-6


def check_manifest(summary: dict, run_dir: Path) -> dict:
    problems = []
    for item in summary["per_run_files"]:
        path = run_dir / item["file"]
        if not path.is_file():
            problems.append(f"缺失 {item['file']}")
        elif path.stat().st_size != item["bytes"]:
            problems.append(f"字节数不符 {item['file']}")
        elif sha256_file(path) != item["sha256"]:
            problems.append(f"sha256 不符 {item['file']}")
    if problems:
        raise SystemExit("产物清单校验失败：" + "；".join(problems[:5]))
    return {"entries": len(summary["per_run_files"]), "mismatches": 0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="配对日块 Bootstrap")
    parser.add_argument("--dataset", default="metr-la", choices=sorted(SUMMARY_FILES))
    parser.add_argument(
        "--dates",
        default="auto",
        choices=("auto", "per-budget", "shared"),
        help="重采样日期是否跨预算共享；auto：METR-LA 保持历史行为（逐预算），PEMS-BAY 共享",
    )
    parser.add_argument(
        "--allow-trial",
        action="store_true",
        help="允许对试跑（trial_params=true）结果做统计；仅用于流程验证",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary", default=None, help="覆盖输入汇总路径（测试用）")
    parser.add_argument("--out", default=None, help="覆盖输出路径（测试用）")
    args = parser.parse_args(argv)

    summary_path = Path(args.summary) if args.summary else ROOT / "reports" / SUMMARY_FILES[args.dataset]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_dir = Path(summary["run_dir"])
    rows = summary["rows"]

    if summary.get("trial_params") and not args.allow_trial:
        raise SystemExit("汇总标记为 trial_params=true（试跑参数）；完整分析请先跑全网格，或加 --allow-trial")

    if args.dates == "auto":
        shared_dates = args.dataset in ("pems-bay", "intel-lab")
    else:
        shared_dates = args.dates == "shared"

    expected_days = EXPECTED_DAYS[args.dataset]

    manifest = check_manifest(summary, run_dir)

    # ---------- 结构检查 ----------
    budgets = sorted({round(float(r["budget"]), 4) for r in rows})
    if tuple(budgets) != EXPECTED_BUDGETS:
        raise SystemExit(f"预算集合异常：{budgets}，期望 {EXPECTED_BUDGETS}")

    grouped: dict[float, dict[str, list[dict]]] = {}
    for row in rows:
        grouped.setdefault(round(float(row["budget"]), 4), {}).setdefault(row["method"], []).append(row)

    for budget, methods in grouped.items():
        seeds = sorted(int(r["seed"]) for r in methods.get("random", []))
        if seeds != list(range(10)):
            raise SystemExit(f"{budget:.0%} 的 Random 种子异常：{seeds}")
        for name in (TARGET, "topk", "greedy_static"):
            if len(methods.get(name, [])) != 1:
                raise SystemExit(f"{budget:.0%} 的 {name} 条目数为 {len(methods.get(name, []))}，期望 1")

    # ---------- 读取数组并校验结构 ----------
    def load_entry(entry: dict) -> tuple[np.ndarray, np.ndarray]:
        payload = np.load(run_dir / entry["run_file"])
        mae = np.asarray(payload["per_step_network_fixed_mae"], dtype=np.float64)
        cells = np.asarray(payload["per_step_valid_cells"], dtype=np.float64)
        if mae.shape != cells.shape:
            raise SystemExit(f"{entry['run_file']} 的 mae / cells 形状不一致")
        if mae.size % STEPS_PER_DAY != 0:
            raise SystemExit(f"数组长度 {mae.size} 不能被 {STEPS_PER_DAY} 整除，拒绝截断")
        if mae.size // STEPS_PER_DAY != expected_days:
            raise SystemExit(
                f"自然日数为 {mae.size // STEPS_PER_DAY}，期望 {expected_days}（dataset={args.dataset}）"
            )
        outage = cells == 0
        if not np.all(~np.isfinite(mae[outage])):
            raise SystemExit(f"{entry['run_file']} 中掉线时刻的 MAE 不是缺失值")
        return mae, cells

    rng = np.random.default_rng(RNG_SEED)
    out_budgets = []
    self_check = {"tolerance": TOL, "items": []}
    shared_weights = None
    all_contrasts: list[tuple[dict, float]] = []

    for budget in EXPECTED_BUDGETS:
        methods = grouped[budget]
        arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in (TARGET, "topk", "greedy_static"):
            arrays[name] = load_entry(methods[name][0])
            mae_i, cells_i = arrays[name]
            if not np.array_equal(cells_i, arrays[TARGET][1]):
                raise SystemExit(f"{budget:.0%} 的 {name} 与 Greedy 的 per_step_valid_cells 不一致")
            if not np.all(np.isfinite(mae_i[cells_i > 0])):
                raise SystemExit(f"{budget:.0%} 的 {name} 在有效时刻存在非有限 MAE")

        # Random：显式按分子/分母聚合，而不是假设逐元素一致
        ref_cells = arrays[TARGET][1]
        num_sum = np.zeros_like(ref_cells)
        den_sum = np.zeros_like(ref_cells)
        for entry in methods["random"]:
            mae, cells = load_entry(entry)
            if cells.shape != ref_cells.shape or not np.array_equal(cells, ref_cells):
                raise SystemExit("Random 种子的 per_step_valid_cells 与其他方法不一致")
            finite = np.isfinite(mae)
            num_sum += np.where(finite, mae * cells, 0.0)
            den_sum += np.where(finite, cells, 0.0)
        arrays["random"] = (num_sum / np.maximum(den_sum, 1), ref_cells)

        def day_blocks(mae: np.ndarray, cells: np.ndarray):
            n_days = mae.size // STEPS_PER_DAY
            m = mae.reshape(n_days, STEPS_PER_DAY)
            c = cells.reshape(n_days, STEPS_PER_DAY)
            valid = np.isfinite(m)
            return np.where(valid, m * c, 0.0).sum(axis=1), np.where(valid, c, 0.0).sum(axis=1)

        day_num = {name: day_blocks(*arrays[name])[0] for name in arrays}
        day_den = {name: day_blocks(*arrays[name])[1] for name in arrays}
        n_days = day_num[TARGET].size

        if shared_dates:
            if shared_weights is None:
                shared_weights = rng.integers(0, n_days, size=(B, n_days))
            weights = shared_weights
        else:
            weights = rng.integers(0, n_days, size=(B, n_days))
        resampled = {
            name: resample_day_blocks(day_num[name], day_den[name], weights) for name in arrays
        }
        point = {name: float(day_num[name].sum() / day_den[name].sum()) for name in arrays}

        # 自校验：与主汇总比对
        expected = {}
        for name in (TARGET, "topk", "greedy_static"):
            expected[name] = float(methods[name][0]["network_fixed_mae"])
        expected["random"] = float(np.mean([r["network_fixed_mae"] for r in methods["random"]]))
        for name, value in point.items():
            diff = abs(value - expected[name])
            self_check["items"].append({"budget": budget, "method": name, "diff": diff})
            if diff > TOL:
                raise SystemExit(f"点估计与主汇总不一致：{budget:.0%} {name} diff={diff:.3e}")
        self_check["passed"] = True

        contrasts = []
        for baseline in BASELINES:
            diff = resampled[TARGET] - resampled[baseline]
            point_diff = point[TARGET] - point[baseline]
            centered = diff - point_diff
            p_raw = (np.count_nonzero(np.abs(centered) >= abs(point_diff)) + 1) / (B + 1)
            lo, hi = np.percentile(diff, [2.5, 97.5])
            contrasts.append({
                "baseline": baseline,
                "point_diff": point_diff,
                "ci95": [float(lo), float(hi)],
                "p_raw": float(p_raw),
            })
        raw_p_values = [c["p_raw"] for c in contrasts]
        adjusted = holm(raw_p_values)
        for contrast, p_adj, p_raw in zip(contrasts, adjusted, raw_p_values):
            contrast["p_holm"] = p_adj
            contrast["significant_after_holm"] = bool(p_adj < 0.05)
            contrast["point_diff"] = round(contrast["point_diff"], 6)
            contrast["ci95"] = [round(v, 6) for v in contrast["ci95"]]
            contrast["p_raw"] = round(p_raw, 8)
            contrast["p_holm"] = round(contrast["p_holm"], 8)
            all_contrasts.append((contrast, float(p_raw)))

        out_budgets.append({
            "budget": budget,
            "days": int(n_days),
            "point_mae": {k: round(v, 6) for k, v in point.items()},
            "contrasts": contrasts,
        })
        print(f"\n预算 {budget:.0%}（{n_days} 天，{B} 次）")
        for c in contrasts:
            print(f"  greedy − {c['baseline']:<14} Δ={c['point_diff']:+.3f} "
                  f"CI95=[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] "
                  f"p_holm={c['p_holm']:.2e} {'*' if c['significant_after_holm'] else ''}")

    # 合并族：四档 × 3 比较 = 12 个比较，统一 Holm（协议预登记的次要族）
    combined_p = holm([p for _, p in all_contrasts])
    for (contrast, _), p_adj in zip(all_contrasts, combined_p):
        contrast["p_holm_12"] = round(float(p_adj), 8)
        contrast["significant_after_holm_12"] = bool(p_adj < 0.05)

    run_id = summary["run_id"]
    prefix = "06_bootstrap_stats" if args.dataset == "metr-la" else f"06_bootstrap_stats_{args.dataset.replace('-', '_')}"
    out = Path(args.out) if args.out else ROOT / "reports" / f"{prefix}_{run_id}_bootstrap_fixed.json"
    if out.exists() and not args.force:
        print(f"已存在 {out.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    payload = {
        "run_id": run_id,
        "dataset": args.dataset,
        "stats_version": "bootstrap_fixed_2026-11-16",
        "source_summary": f"reports/{SUMMARY_FILES[args.dataset]}",
        "source_summary_sha256": sha256_file(summary_path),
        "fingerprints": summary["fingerprints"],
        "metric": "network_fixed_mae, per-step weighted by valid cells",
        "p_value_method": "centered paired day-block bootstrap, two-sided",
        "resamples": B,
        "rng_seed": RNG_SEED,
        "steps_per_day": STEPS_PER_DAY,
        "expected_days": expected_days,
        "dates_shared_across_budgets": bool(shared_dates),
        "family": "per-budget, 3 contrasts, Holm on unrounded p",
        "combined_family": {
            "size": len(all_contrasts),
            "method": "4 budgets x 3 contrasts, single Holm on unrounded p",
        },
        "random_seeds": list(range(10)),
        "manifest": manifest,
        "self_check": self_check,
        "budgets": out_budgets,
        "script_sha256": sha256_file(Path(__file__)),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
