"""生成合成汇总，用于验证 06 的 BAY 适配（不接触 reports/ 与真实产物）。

产出 stage2/out/synth/：4 档 × 13 条方法（10 Random 种子 + 3 确定性）、37 天 × 288 步的
逐时刻数组，以及带 sha256 清单的 summary.json。仅供流程自检。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "stage2" / "out" / "synth"
STEPS = 37 * 288
BUDGETS = (0.1, 0.2, 0.3, 0.5)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    cells = rng.integers(200, 326, size=STEPS).astype(np.int32)
    cells[::97] = 0  # 少量掉线时刻

    arrays: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for budget in BUDGETS:
        base = 2.0 + 0.8 * budget
        for seed in range(10):
            key = f"b{int(budget*100):02d}_random_s{seed}.npz"
            arrays[key] = np.where(cells > 0, base + 0.3 + rng.normal(0, 0.05, STEPS), np.nan)
            rows.append({"budget": budget, "method": "random", "seed": seed, "run_file": key,
                         "network_fixed_mae": float(np.nansum(arrays[key] * cells) / cells.sum())})
        for name, offset in (("topk", 0.5), ("greedy_static", 0.6), ("greedy", 0.0)):
            key = f"b{int(budget*100):02d}_{name}.npz"
            arrays[key] = np.where(cells > 0, base + offset + rng.normal(0, 0.05, STEPS), np.nan)
            rows.append({"budget": budget, "method": name, "seed": -1, "run_file": key,
                         "network_fixed_mae": float(np.nansum(arrays[key] * cells) / cells.sum())})

    per_run = []
    for key, mae in arrays.items():
        np.savez_compressed(
            OUT / key,
            per_step_network_fixed_mae=mae.astype(np.float32),
            per_step_valid_cells=cells,
        )
        path = OUT / key
        per_run.append({"file": key, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "bytes": path.stat().st_size})

    summary = {
        "run_id": "synthetic_pems_bay",
        "run_dir": str(OUT),
        "trial_params": True,
        "fingerprints": {},
        "per_run_files": per_run,
        "rows": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"合成汇总写入 {OUT / 'summary.json'}（{len(rows)} 条，{STEPS} 步）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
