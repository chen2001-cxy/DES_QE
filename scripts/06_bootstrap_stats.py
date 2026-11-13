"""配对自然日块 Bootstrap（中心化检验版）。

对应 GPT 14：
- p 值改为**中心化**配对日块 Bootstrap（不把普通 bootstrap 的跨零比例当 p 值）；
- Holm 使用未舍入 p 值；
- 运行前核对产物清单（存在/字节/sha256）与结构（预算、种子、整日数、分母一致）；
- 点估计与主汇总程序化比对，不一致拒绝写结果；
- 结果按 run_id 版本化，默认拒绝覆盖。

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from qe.io import sha256_file  # noqa: E402

B = 10000
RNG_SEED = 20261112
STEPS_PER_DAY = 288
EXPECTED_BUDGETS = (0.1, 0.2, 0.3, 0.5)
BASELINES = ("random", "topk", "greedy_static")
TARGET = "greedy"
TOL = 1e-6


def holm(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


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
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    summary_path = ROOT / "reports" / "04_baselines_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_dir = Path(summary["run_dir"])
    rows = summary["rows"]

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
        if mae.size // STEPS_PER_DAY != 24:
            raise SystemExit(f"自然日数为 {mae.size // STEPS_PER_DAY}，期望 24")
        outage = cells == 0
        if not np.all(~np.isfinite(mae[outage])):
            raise SystemExit(f"{entry['run_file']} 中掉线时刻的 MAE 不是缺失值")
        return mae, cells

    rng = np.random.default_rng(RNG_SEED)
    out_budgets = []
    self_check = {"tolerance": TOL, "items": []}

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

        weights = rng.integers(0, n_days, size=(B, n_days))
        resampled = {name: (weights @ day_num[name]) / (weights @ day_den[name]) for name in arrays}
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
        adjusted = holm([c["p_raw"] for c in contrasts])
        for contrast, p_adj in zip(contrasts, adjusted):
            contrast["p_holm"] = p_adj
            contrast["significant_after_holm"] = bool(p_adj < 0.05)
            contrast["point_diff"] = round(contrast["point_diff"], 6)
            contrast["ci95"] = [round(v, 6) for v in contrast["ci95"]]
            contrast["p_raw"] = round(contrast["p_raw"], 8)
            contrast["p_holm"] = round(contrast["p_holm"], 8)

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

    run_id = summary["run_id"]
    out = ROOT / "reports" / f"06_bootstrap_stats_{run_id}.json"
    if out.exists() and not args.force:
        print(f"已存在 {out.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    payload = {
        "run_id": run_id,
        "source_summary": "reports/04_baselines_summary.json",
        "source_summary_sha256": sha256_file(summary_path),
        "fingerprints": summary["fingerprints"],
        "metric": "network_fixed_mae, per-step weighted by valid cells",
        "p_value_method": "centered paired day-block bootstrap, two-sided",
        "resamples": B,
        "rng_seed": RNG_SEED,
        "steps_per_day": STEPS_PER_DAY,
        "family": "per-budget, 3 contrasts, Holm on unrounded p",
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
