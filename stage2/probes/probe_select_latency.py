"""试用：动态 Greedy 的逐步选择时延（只读第一阶段产物，不改任何代码）。

目的
----
`04_run_baselines.py` 只记录整段 `selection_seconds`，没有逐步时延。
本脚本在不修改 `src/qe/` 的前提下，复刻 `select_greedy_online` 的循环并计时，
再用**逐位对比**证明复刻与官方实现一致；输出只写 `stage2/out/`。

边界
----
- 只读 `data_processed/metr_la_v2/` 与 `runs/recon_fit/params.json`；
- 结果带 "probe": true 标记，不得作为正式结果引用；
- 步骤数可小于测试段全长，届时年龄初始化与官方全段运行不同，不能与 `04` 的
  `selection_seconds` 直接相除对比。

用法
----
    python stage2/probes/probe_select_latency.py --steps 1000 --k 21 62
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from qe.data import last_valid_before, load_dataset  # noqa: E402
from qe.select import _greedy_pick, select_greedy_online, train_variability  # noqa: E402


def timed_greedy(
    laplacian: np.ndarray,
    alpha: float,
    beta: float,
    k: int,
    values: np.ndarray,
    valid: np.ndarray,
    variability: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """与 qe.select.select_greedy_online 同逻辑，额外记录每步耗时（秒）。"""
    n_nodes = laplacian.shape[0]
    steps = values.shape[0]
    prior = alpha * np.asarray(laplacian, dtype=np.float64) + beta * np.eye(n_nodes)
    base = np.linalg.inv(prior)
    base_diag = np.diag(base).copy()
    observation_weight = 1.0 - beta

    masks = np.zeros((steps, n_nodes), dtype=bool)
    state = np.asarray(variability, dtype=np.float64).copy()
    last_step = np.full(n_nodes, -1, dtype=np.int64)
    age = np.full(n_nodes, 1000.0, dtype=np.float64)
    per_step = np.zeros(steps)

    for t in range(steps):
        t0 = time.perf_counter()
        weights = state * (1.0 - gamma ** np.minimum(age, 1000.0))
        if weights.sum() <= 0:
            weights = np.ones(n_nodes)
        chosen = _greedy_pick(base.copy(), base_diag.copy(), weights, k, observation_weight=observation_weight)
        masks[t, chosen] = True
        m = masks[t] & valid[t]
        age = np.where(m, 0.0, age + 1.0)
        per_step[t] = time.perf_counter() - t0
        if m.any():
            last_step[m] = t
    return masks, per_step


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--k", type=int, nargs="+", default=[21, 62])
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "configs/experiment_la_v2.yaml").read_text(encoding="utf-8"))
    params = json.loads(
        (ROOT / cfg["output_root"] / "recon_fit" / "params.json").read_text(encoding="utf-8")
    )
    chosen = params["chosen"]
    alpha, beta = float(chosen["alpha"]), float(chosen["beta"])
    gamma = float(chosen.get("blend_gamma", 0.9))

    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    sl = ds.split.test
    n = min(args.steps, sl.stop - sl.start)
    values = ds.values[sl].astype(np.float64)[:n]
    valid = ds.valid_mask[sl][:n]
    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))

    records = {"probe": True, "note": "试用数字，不得作为正式结果引用", "steps": n, "results": []}
    for k in args.k:
        t0 = time.perf_counter()
        masks, per_step = timed_greedy(ds.laplacian_norm, alpha, beta, k, values, valid, variability, gamma)
        wall = time.perf_counter() - t0

        ref = select_greedy_online(
            ds.laplacian_norm, alpha, beta, k, values, valid, variability, gamma=gamma
        )
        same = bool(np.array_equal(masks, ref.masks))

        ms = per_step * 1e3
        rec = {
            "k": int(k),
            "equivalent_to_official": same,
            "per_step_ms": {
                "mean": float(ms.mean()),
                "median": float(np.median(ms)),
                "p95": float(np.percentile(ms, 95)),
                "max": float(ms.max()),
            },
            "total_seconds": float(wall),
            "selected_per_step": int(k),
        }
        records["results"].append(rec)
        print(
            f"K={k:<4} 等效={same}  每步 均值 {rec['per_step_ms']['mean']:.2f} / "
            f"中位 {rec['per_step_ms']['median']:.2f} / P95 {rec['per_step_ms']['p95']:.2f} ms  "
            f"总 {wall:.1f}s / {n} 步"
        )

    out_dir = ROOT / "stage2" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "probe_select_latency.json"
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
