"""动态 Greedy 三种变异性口径的验证段 A/B（可复核结果文件）。

对应 GPT 10 §4：三口径比较不能只写在文档里，必须落盘可复核。
只使用验证段，不碰测试段；冻结参数直接读 `runs/recon_fit/params.json`。
"""

from __future__ import annotations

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
from qe.select import budget_size, select_greedy_online, train_variability  # noqa: E402

MODES = ("raw", "interval_normalized", "fixed")


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs/experiment_la_v2.yaml").read_text(encoding="utf-8"))
    fit_dir = ROOT / cfg["output_root"] / "recon_fit"
    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    allowed = {"alpha", "beta", "prior", "ewma_rho", "blend_gamma"}
    chosen = ReconConfig(**{k: v for k, v in params["chosen"].items() if k in allowed})
    config_path = ROOT / "configs/experiment_la_v2.yaml"
    ok, message = registry.verify_config_hash(params.get("config_sha256"), config_path)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    ok, message, data_fingerprint = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / cfg["processed_dir"]
    )
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr)
        return 1

    climo = np.load(fit_dir / "climatology.npy")

    ds = load_dataset(cfg["dataset"], root=ROOT, processed_dir=str(ROOT / cfg["processed_dir"]))
    sl = ds.split.val
    values = ds.values[sl].astype(np.float64)
    valid = ds.valid_mask[sl]
    raw = ds.values_raw[sl]
    clim = climatology_series(climo, ds.timestamps[sl])
    initial_last = last_valid_before(ds, sl.start)
    recon = LaplacianReconstructor(ds.laplacian_norm, chosen)
    variability = train_variability(ds.values, ds.valid_mask, ds.split_range("train"))
    k = budget_size(float(cfg["reconstructor"]["fit_budget_fraction"]), ds.n_nodes)

    rows = []
    for mode in MODES:
        t0 = time.time()
        selection = select_greedy_online(
            ds.laplacian_norm, chosen.alpha, chosen.beta, k, values, valid, variability,
            gamma=chosen.blend_gamma, rho=0.9, mode="staleness", variability_mode=mode,
        )
        est = recon.trajectory(values, valid, selection.masks, climatology=clim, initial_last=initial_last).estimates
        metrics = trajectory_metrics(est, raw, valid, selection.masks, ds.scaler)
        rows.append({
            "variability_mode": mode,
            "mae": round(metrics.mae, 6),
            "rmse": round(metrics.rmse, 6),
            "network_fixed_mae": round(metrics.network_fixed_mae, 6),
            "replacement_ratio": round(selection.replacement_ratio(), 6),
            "seconds": round(time.time() - t0, 2),
            "k": k,
            "gamma": chosen.blend_gamma,
            "selection_meta": selection.meta,
        })
        print(f"{mode:<20} MAE={metrics.mae:.4f} RMSE={metrics.rmse:.4f} "
              f"固定分母={metrics.network_fixed_mae:.4f} 替换比={selection.replacement_ratio():.3f}")

    payload = {
        "split": "val",
        "steps": int(sl.stop - sl.start),
        "budget_fraction": float(cfg["reconstructor"]["fit_budget_fraction"]),
        "rows": rows,
        "config_sha256": qe_io.sha256_file(config_path),
        "params_sha256": qe_io.sha256_file(fit_dir / "params.json"),
        "params_config_sha256": params.get("config_sha256"),
        "data_fingerprint": data_fingerprint,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = ROOT / "reports" / "04b_greedy_variability_ab.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
