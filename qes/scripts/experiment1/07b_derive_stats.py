"""从 07 缓存派生统计（方案 A/B 的复核补充）。

不重新生成轨迹：读取指定的 `07_*high_order_full_*.json` 与其配对的 `.npz`，
计算有符号均值、平均绝对交互、正负计数、阈值计数、二阶统计与配对边际差异。

与旧版的区别：
- 必须显式 `--input`（不再按文件名字典序猜最新）；
- 校验 JSON 与 NPZ 配对（JSON 记录的 npz 哈希）；
- 阈值/重采样次数可覆盖，输出路径包含生效参数身份；
- 默认拒绝覆盖，`--force` 才写。
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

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
    parser.add_argument("--input", required=True, help="07 的 JSON 路径（同目录需有同名 .npz）")
    parser.add_argument("--thresholds", default=None, help="逗号分隔的绝对阈值，覆盖 07 配置")
    parser.add_argument("--relative-thresholds", default=None)
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=2031)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    src = (ROOT / args.input).resolve() if not Path(args.input).is_absolute() else Path(args.input)
    if not src.is_file():
        print(f"找不到输入 {src}", file=sys.stderr)
        return 1
    npz_path = src.with_suffix(".npz")
    if not npz_path.is_file():
        print(f"缺少配对的 npz：{npz_path}", file=sys.stderr)
        return 1

    payload = json.loads(src.read_text(encoding="utf-8"))
    parent_script = payload.get("script_sha256")
    if parent_script is None:
        print("提示：输入 JSON 未记录 script_sha256（旧版产物），本次标记 source_verified=false", file=sys.stderr)
    recorded_npz = payload.get("npz_sha256") or payload.get("parent_npz_sha256")
    if recorded_npz is not None and recorded_npz != sha256(npz_path):
        print("JSON 与 NPZ 配对校验失败（哈希不一致）", file=sys.stderr)
        return 1

    cache = np.load(npz_path)
    cfg = payload["config"]
    thresholds = [float(x) for x in (args.thresholds.split(",") if args.thresholds else cfg.get("thresholds", [0.001, 0.01, 0.05, 0.1]))]
    rel_thresholds = [float(x) for x in (args.relative_thresholds.split(",") if args.relative_thresholds else cfg.get("relative_thresholds", [0.01, 0.05, 0.1]))]
    if args.bootstrap is not None and args.bootstrap <= 0:
        print("--bootstrap 必须为正整数", file=sys.stderr)
        return 1
    reps = int(args.bootstrap if args.bootstrap is not None else (10000 if payload.get("mode") == "full" else 200))
    if not thresholds or min(thresholds) <= 0 or not rel_thresholds or min(rel_thresholds) <= 0:
        print("阈值必须为正数", file=sys.stderr)
        return 1
    if reps <= 0:
        print("bootstrap 次数必须为正", file=sys.stderr)
        return 1

    effective = {
        "thresholds": thresholds,
        "relative_thresholds": rel_thresholds,
        "bootstrap": reps,
        "bootstrap_seed": args.bootstrap_seed,
    }
    tag = hashlib.sha256(json.dumps(effective, sort_keys=True).encode()).hexdigest()[:8]
    stem = src.stem.removeprefix("07_").replace("high_order_full_", "").replace("high_order_", "")
    dst = ROOT / "reports" / f"07b_derived_{stem}_{tag}.json"
    if dst.exists() and not args.force:
        print(f"已存在 {dst.name}；如需覆盖请加 --force", file=sys.stderr)
        return 1

    out = {
        "derived_from": src.name,
        "parent_sha256": sha256(src),
        "parent_script_sha256": parent_script,
        "code_identity_recorded": parent_script is not None,
        "pairing_verified": recorded_npz is not None and recorded_npz == sha256(npz_path),
        "parent_npz_sha256": sha256(npz_path),
        "script_sha256": sha256(Path(__file__)),
        "analysis_version": "07b-v3",
        "effective": effective,
        "note": "U/I3 以 float64 保存；相对尺度改用同池同 K 的平均随机选择遗憾（K=2/3）",
        "results": {},
    }

    for name, res in payload["results"].items():
        U = cache[f"{name}_U"].astype(np.float64)
        I3 = cache[f"{name}_I3"].astype(np.float64)
        days = cache[f"{name}_days"]
        size = len(res["nodes"])
        subsets = subsets_of(size)
        index = {s: i for i, s in enumerate(subsets)}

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
        u_at_s = U[[index[s] for s in subsets if len(s) == 3]]
        pairs_all = [s for s in subsets if len(s) == 2]
        triples_all = [s for s in subsets if len(s) == 3]
        U2 = U[[index[s] for s in pairs_all]]
        U3 = U[[index[s] for s in triples_all]]
        # 同池同 K 的平均随机选择遗憾（对候选子集均匀取平均）
        scale2_mean = float((U2.max(axis=0) - U2).mean())
        scale3_mean = float((U3.max(axis=0) - U3).mean())
        i3_stats["random_regret_k3"] = scale3_mean
        i3_stats["mean_abs_over_random_regret_k3"] = (
            float(abs_flat.mean() / scale3_mean) if scale3_mean > 1e-9 else None
        )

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
            "random_regret_k2": scale2_mean,
            "mean_abs_over_random_regret_k2": (
                float(np.abs(I2).mean() / scale2_mean) if scale2_mean > 1e-9 else None
            ),
        }

        diffs = []
        for i, j, k in itertools.combinations(range(size), 3):
            base = U[index[()]]
            pair_idx = {(i, j): index[(i, j)], (i, k): index[(i, k)], (j, k): index[(j, k)]}
            triple = index[(i, j, k)]
            for node, ctx in ((i, (j, k)), (j, (i, k)), (k, (i, j))):
                diffs.append((U[triple] - U[pair_idx[ctx]]) - (U[index[(node,)]] - base))
        d_mat = np.stack(diffs)
        d_flat = d_mat.ravel()
        boots = day_block_bootstrap(d_flat, np.tile(days, d_mat.shape[0]), reps, args.bootstrap_seed)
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
        }
        first = thresholds[0]
        print(f'{name:<12} signed={i3_stats["signed_mean"]:+.2e} mean|I3|={i3_stats["mean_abs"]:.2e} '
              f'>{first}={i3_stats["over_abs"][f"{first}"]["count"]}')

    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {dst.name}（生效：{effective}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
