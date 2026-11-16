"""试用：PEMS-BAY 上不同先验/预算/缓存条件的重建计时（检查点 B 的成本证据）。

只读：加载 `data_processed/pems_bay_v2/`，不改任何产物；结果写入 `stage2/out/`。
每个组合跑两次：第一次记 cold（含首次求解缓存填充），第二次记 warm。

用法：
    python stage2/probes/probe_prior_timing.py --steps 1000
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
from qe.recon import LaplacianReconstructor, ReconConfig, build_climatology, climatology_series  # noqa: E402
from qe.select import budget_size  # noqa: E402

BUDGETS = (0.1, 0.5)


def masks_for(n: int, n_nodes: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, n_nodes), dtype=bool)
    for t in range(n):
        mask[t, rng.choice(n_nodes, size=k, replace=False)] = True
    return mask


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((ROOT / "configs/experiment_bay_v2.yaml").read_text(encoding="utf-8"))
    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    part = ds.split.val
    n = min(args.steps, part.stop - part.start)
    values = ds.values[part].astype(np.float64)[:n]
    valid = ds.valid_mask[part][:n]
    clim_table = build_climatology(ds.values, ds.valid_mask, ds.timestamps, ds.split_range("train"))
    clim = climatology_series(clim_table, ds.timestamps[part][:n])
    initial_last = last_valid_before(ds, part.start)

    records = {"steps": n, "budgets": {}, "note": "试用计时，不用于结论"}
    for fraction in BUDGETS:
        k = budget_size(fraction, ds.n_nodes)
        mask = masks_for(n, ds.n_nodes, k, seed=0)
        per_budget = {"k": int(k), "priors": {}}
        for prior in cfg["reconstructor"]["prior_modes"]:
            rc = ReconConfig(prior=prior, alpha=0.05, beta=0.6, ewma_rho=0.9, blend_gamma=0.9)
            model = LaplacianReconstructor(ds.laplacian_norm, rc)
            runs = {}
            for label in ("cold", "warm"):
                t0 = time.perf_counter()
                model.trajectory(values, valid, mask, climatology=clim, initial_last=initial_last)
                seconds = time.perf_counter() - t0
                runs[label] = round(seconds, 3)
            per_step = runs["warm"] / n
            per_budget["priors"][prior] = {
                "cold_seconds": runs["cold"],
                "warm_seconds": runs["warm"],
                "warm_per_step_ms": round(per_step * 1e3, 4),
                "estimated_val_seconds_warm": round(per_step * (part.stop - part.start), 1),
            }
            print(
                f"预算 {fraction:.0%} K={k:<3} {prior:<14} cold {runs['cold']:6.2f}s  "
                f"warm {runs['warm']:6.2f}s  每步 {per_step*1e3:5.2f} ms"
            )
        records["budgets"][f"{fraction:.2f}"] = per_budget

    out_dir = ROOT / "stage2" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "probe_prior_timing.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
