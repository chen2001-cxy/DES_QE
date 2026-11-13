"""从 07 的缓存结果派生统计（方案 A/B 的复核补充）。

不重新生成轨迹：读取 `07_high_order_full_*.npz` 中的 U / I3，计算
- 有符号均值、平均绝对交互、绝对值分位、正负计数；
- 各绝对/相对阈值的超阈计数与比例（不再四舍五入成 0）；
- 二阶交互统计；
- 同节点同时间的配对边际差异 D_{i,t}(C) 及其日块区间。

输出是**派生结果**，记录父产物哈希与本脚本哈希；不覆盖 07 原始 JSON。
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from qe.combine import day_block_bootstrap  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subsets_of(size: int):
    out = [()]
    for k in range(1, 4):
        out.extend(itertools.combinations(range(size), k))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="从 07 缓存重算统计（不重跑轨迹）")
    parser.add_argument("--thresholds", default=None, help="逗号分隔的绝对阈值，覆盖 07 配置")
    parser.add_argument("--relative-thresholds", default=None)
    parser.add_argument("--bootstrap", type=int, default=None, help="覆盖 bootstrap 次数")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    src = sorted((ROOT / "reports").glob("07_high_order_full_*.json"))
    if not src:
        print("未找到 07 结果，请先运行 scripts/07_high_order_analysis.py", file=sys.stderr)
        return 1
    src = src[-1]
    npz_path = src.with_suffix(".npz")
    payload = json.loads(src.read_text(encoding="utf-8"))
    cache = np.load(npz_path)

    cfg = payload["config"]
    stages = payload.get("stages", {})
    thresholds = [float(x) for x in cfg.get("thresholds", [0.001, 0.01, 0.05, 0.1])]
    rel_thresholds = [float(x) for x in cfg.get("relative_thresholds", [0.01, 0.05, 0.1])]
    reps = 10000 if payload.get("mode") == "full" else 200
    if args.thresholds:
        thresholds = [float(x) for x in args.thresholds.split(",")]
    if args.relative_thresholds:
        rel_thresholds = [float(x) for x in args.relative_thresholds.split(",")]
    if args.bootstrap:
        reps = args.bootstrap

    out = {
        "derived_from": src.name,
        "parent_sha256": sha256(src),
        "parent_npz_sha256": sha256(npz_path),
        "script_sha256": sha256(Path(__file__)),
        "analysis_version": "07b-v1",
        "note": "U/I3 以 float32 保存；本派生统计受该精度限制，不宣称恢复 float64 精度",
        "results": {},
    }

    for name, res in payload["results"].items():
        U = cache[f"{name}_U"].astype(np.float64)
        I3 = cache[f"{name}_I3"].astype(np.float64)
        steps = cache[f"{name}_steps"]
        days = cache[f"{name}_days"]
        labels = cache[f"{name}_labels"]
        size = len(res["nodes"])
        subsets = subsets_of(size)
        index = {s: i for i, s in enumerate(subsets)}

        # ---------- 三阶统计 ----------
        flat = I3.ravel()
        abs_flat = np.abs(flat)
        i3_stats = {
            "signed_mean": float(flat.mean()),
            "mean_abs": float(abs_flat.mean()),
            "median_abs": float(np.median(abs_flat)),
            "p95_abs": float(np.percentile(abs_flat, 95)),
            "max_abs": float(abs_flat.max()),
            "positive": int((flat > 0).sum()),
            "negative": int((flat < 0).sum()),
            "n": int(flat.size),
            "over_abs": {f"{t}": {"count": int((abs_flat > t).sum()), "ratio": float((abs_flat > t).mean())} for t in thresholds},
        }
        # 相对强度：|I3| / max(|U(S)|, eps)
        u_at_s = U[[index[s] for s in subsets if len(s) == 3]]
        rel = abs_flat.reshape(I3.shape) / np.maximum(np.abs(u_at_s), 1e-9)
        rel_flat = rel.ravel()
        i3_stats["over_rel"] = {
            f"{t}": {"count": int((rel_flat > t).sum()), "ratio": float((rel_flat > t).mean())}
            for t in rel_thresholds
        }

        # ---------- 二阶统计 ----------
        pairs = [s for s in subsets if len(s) == 2]
        I2 = np.stack([
            U[index[(i, j)]] - U[index[(i,)]] - U[index[(j,)]] + U[index[()]]
            for i, j in pairs
        ])
        i2_stats = {
            "signed_mean": float(I2.mean()),
            "mean_abs": float(np.abs(I2).mean()),
            "max_abs": float(np.abs(I2).max()),
            "positive": int((I2 > 0).sum()),
            "negative": int((I2 < 0).sum()),
            "over_abs": {f"{t}": int((np.abs(I2) > t).sum()) for t in thresholds},
        }

        # ---------- 配对边际差异 D_{i,t}(C) ----------
        # 对每个三元组 (i,j,k)，分别取 C={j,k} 加 i、C={i,k} 加 j、C={i,j} 加 k，
        # 再减去同一节点在空集上的边际 U({i})-U(∅)。
        diffs = []
        for i, j, k in itertools.combinations(range(size), 3):
            base = U[index[()]]
            pairs_idx = {(i, j): index[(i, j)], (i, k): index[(i, k)], (j, k): index[(j, k)]}
            triple = index[(i, j, k)]
            for node, ctx in ((i, (j, k)), (j, (i, k)), (k, (i, j))):
                pair_u = U[pairs_idx[ctx]]
                triple_u = U[triple]
                singleton_u = U[index[(node,)]]
                d = (triple_u - pair_u) - (singleton_u - base)
                diffs.append(d)
        d_mat = np.stack(diffs)  # (3 * n_triples, T)
        d_days = np.tile(days, d_mat.shape[0])
        d_flat = d_mat.ravel()
        boots = day_block_bootstrap(d_flat, d_days, reps, 2031)
        d_stats = {
            "mean": float(d_flat.mean()),
            "mean_abs": float(np.abs(d_flat).mean()),
            "p95_abs": float(np.percentile(np.abs(d_flat), 95)),
            "positive_ratio": float((d_flat > 0).mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n": int(d_flat.size),
        }

        out["results"][name] = {
            "I3": i3_stats,
            "I2": i2_stats,
            "paired_marginal_diff": d_stats,
            "by_state_I3_signed": {k: float(v["mean"]) for k, v in res["i3"]["by_state"].items()},
        }
        print(f'{name:<12} signed={i3_stats["signed_mean"]:+.2e} mean|I3|={i3_stats["mean_abs"]:.2e} '
              f'>0.001={i3_stats["over_abs"]["0.001"]["count"]} rel>0.01={i3_stats["over_rel"]["0.01"]["count"]} '
              f'D={d_stats["mean"]:+.2e}')

    dst = ROOT / "reports" / f"07b_derived_{src.stem.replace('07_high_order_', '')}.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
