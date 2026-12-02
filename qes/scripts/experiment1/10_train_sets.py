"""方案 C2：Deep Sets 与两个低阶对照的最小比较。

数据来自 `09` 缓存（共享历史，标签 float64）。按日期划分：
第 1–6 天训练，7–9 天早停，10–12 天开发期评估。
评价：效用 MAE/RMSE、固定预算 K=1,2,3 的排序与选择遗憾。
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
from qe.set_ridge import fit_ridge, predict as ridge_predict, set_features  # noqa: E402
from qe.sets_model import AdditiveSet, DeepSets  # noqa: E402
from qe.sets_scaling import fit_label_scale, from_scaled, to_scaled  # noqa: E402


def load_cache(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.float64),
        "losses": data["losses"].astype(np.float64),
        "masks": data["masks"].astype(bool),
        "z": data["z"].astype(np.float64),
        "ctx": data["ctx"].astype(np.float64),
        "dataset": str(data["dataset"]) if "dataset" in data else "metr-la",
    }


def split_by_day(ctx: np.ndarray, cfg: dict):
    days = ctx[:, 0].astype(int)
    n_train = int(cfg["split"]["train_days"])
    n_val = int(cfg["split"]["val_days"])
    return days < n_train, (days >= n_train) & (days < n_train + n_val), days >= n_train + n_val


def standardize(train: np.ndarray, others: list[np.ndarray]):
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return [(x - mean) / std for x in [train] + others]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "bias": float(err.mean())}


def per_k_mae(labels: np.ndarray, pred: np.ndarray, sizes: np.ndarray) -> dict:
    return {f"K={k}": float(np.abs(pred[sizes == k] - labels[sizes == k]).mean()) for k in (1, 2, 3)}


def selection_metrics(labels: np.ndarray, losses: np.ndarray, masks: np.ndarray, pred: np.ndarray) -> dict:
    """按预算 K 在预测效用最大的集合中选一个，报告真实损失与遗憾。"""
    sizes = masks.sum(axis=1)
    out = {}
    for k in (1, 2, 3):
        idx = np.where(sizes == k)[0]
        if idx.size == 0:
            continue
        pick = idx[np.argmax(pred[idx])]
        best = idx[np.argmax(labels[idx])]
        out[f"K={k}"] = {
            "selected_loss": float(losses[pick]),
            "optimal_loss": float(losses[best]),
            "regret": float(labels[best] - labels[pick]),
            "random_regret": float(labels[best] - labels[idx].mean()),
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=None)
    parser.add_argument("--dataset", default="metr-la")
    parser.add_argument("--experiment", default="configs/experiment_la_v2.yaml")
    parser.add_argument("--sets-config", default="configs/sets_c.yaml")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-contexts", type=int, default=8)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    import torch

    exp_path = ROOT / args.experiment
    exp = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    fit_dir = ROOT / exp["output_root"] / "recon_fit"
    params = json.loads((fit_dir / "params.json").read_text(encoding="utf-8"))
    ok, message = registry.verify_config_hash(params.get("config_sha256"), exp_path)
    if not ok:
        print(message, file=sys.stderr)
        return 1
    ok, message, data_fp = registry.verify_data_fingerprint(
        params.get("data_fingerprint"), ROOT / exp["processed_dir"]
    )
    if not ok:
        print(f"数据一致性校验失败：{message}", file=sys.stderr)
        return 1

    cfg = yaml.safe_load((ROOT / args.sets_config).read_text(encoding="utf-8"))
    dataset_tag = str(args.dataset).replace("-", "")
    if args.cache:
        cache_path = Path(args.cache)
    else:
        patterns = [f"09_set_cache_{dataset_tag}_*.npz"]
        if dataset_tag == "metrla":
            patterns.append("09_set_cache_full_*.npz")
        candidates = sorted(p for pat in patterns for p in (ROOT / "reports").glob(pat))
        if not candidates:
            print(f"找不到 {args.dataset} 的集合缓存；请显式给 --cache", file=sys.stderr)
            return 1
        cache_path = candidates[-1]
    data = load_cache(cache_path)
    cache_dataset = str(data.get("dataset", "metr-la"))
    if cache_dataset.replace("-", "") != dataset_tag:
        print(f"缓存数据集为 {cache_dataset}，与 --dataset {args.dataset} 不一致；拒绝运行", file=sys.stderr)
        return 1
    labels, losses, masks, z, ctx = data["labels"], data["losses"], data["masks"], data["z"], data["ctx"]
    tr, va, te = split_by_day(ctx, cfg)
    # 特征标准化只用训练分区（每节点特征维度）
    z_mean = z[tr].mean(axis=(0, 1), keepdims=True)
    z_std = z[tr].std(axis=(0, 1), keepdims=True)
    z_std[z_std < 1e-8] = 1.0
    zs = (z - z_mean) / z_std
    label_scale = fit_label_scale(labels[tr])

    seeds = args.seed or [0, 1, 2]
    results = {"models": {}, "split": {"train": int(tr.sum()), "val": int(va.sum()), "eval": int(te.sum())},
               "cache": cache_path.name, "cache_sha256": qe_io.sha256_file(cache_path),
               "dataset": args.dataset,
               "sets_config": qe_io.sha256_file_normalized(ROOT / args.sets_config),
               "identity": {
                   "experiment_config": qe_io.sha256_file_normalized(exp_path),
                   "params": qe_io.sha256_file(fit_dir / "params.json"),
                   "data": data_fp,
                   "sets_config": qe_io.sha256_file_normalized(ROOT / args.sets_config),
                   "script": qe_io.sha256_file(Path(__file__)),
               },
               "per_day_note": "per_day 为逐日预测 MAE；逐日选择遗憾见 10b",
               "label_scale": float(label_scale), "label_scale_rule": "只除以训练段标准差，不减均值",
               "training": {"epochs": args.epochs, "batch_contexts": args.batch_contexts,
                            "lr": 1e-3, "hidden": 32, "seeds": seeds, "device": args.device},
               "code_identity": {
                   "script": qe_io.sha256_file(Path(__file__)),
                   "sets_model": qe_io.sha256_file(ROOT / "src/qe/sets_model.py"),
               },
               "weights": {}, "ridge_model": {}}
    t0 = time.time()

    for model_name in ("deepset", "additive", "ridge2"):
        results["models"][model_name] = []
        for seed in seeds:
            torch.manual_seed(seed)
            if model_name in ("deepset", "additive"):
                model = DeepSets(z.shape[2], z.shape[2], 32) if model_name == "deepset" else AdditiveSet(z.shape[2], z.shape[2], 32)
                model = model.to(args.device)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                loss_fn = torch.nn.MSELoss()
                best = {"mae": np.inf, "state": None}
                for _ in range(args.epochs):
                    model.train()
                    perm = np.random.default_rng(seed + 7).permutation(np.where(tr)[0])
                    for start in range(0, len(perm), args.batch_contexts):
                        idx = perm[start:start + args.batch_contexts]
                        zz = torch.tensor(zs[idx], dtype=torch.float32, device=args.device)
                        mm = torch.tensor(masks[idx], dtype=torch.bool, device=args.device)
                        yy = torch.tensor(to_scaled(labels[idx], label_scale), dtype=torch.float32, device=args.device)
                        b, s = len(idx), labels.shape[1]
                        zf = zz.repeat_interleave(s, dim=0)
                        mf = mm.reshape(b * s, -1)
                        cf = zz.mean(dim=1).repeat_interleave(s, dim=0)
                        pred = model(zf, cf, mf).reshape(b, s)
                        opt.zero_grad(); loss_fn(pred, yy).backward(); opt.step()
                    model.eval()
                    with torch.no_grad():
                        idx = np.where(va)[0]
                        zz = torch.tensor(zs[idx], dtype=torch.float32, device=args.device)
                        mm = torch.tensor(masks[idx], dtype=torch.bool, device=args.device)
                        pred = model(zz.repeat_interleave(labels.shape[1], 0),
                                     zz.mean(dim=1).repeat_interleave(labels.shape[1], 0),
                                     mm.reshape(-1, z.shape[1])).reshape(len(idx), -1).cpu().numpy()
                    val_mae = float(np.abs(from_scaled(pred, label_scale) - labels[idx]).mean())
                    if val_mae < best["mae"]:
                        best = {"mae": val_mae, "state": {k: v.clone() for k, v in model.state_dict().items()}}
                model.load_state_dict(best["state"])
                model.eval()
                with torch.no_grad():
                    idx = np.where(te)[0]
                    zz = torch.tensor(zs[idx], dtype=torch.float32, device=args.device)
                    mm = torch.tensor(masks[idx], dtype=torch.bool, device=args.device)
                    pred = model(zz.repeat_interleave(labels.shape[1], 0),
                                 zz.mean(dim=1).repeat_interleave(labels.shape[1], 0),
                                 mm.reshape(-1, z.shape[1])).reshape(len(idx), -1).cpu().numpy()
                pred = from_scaled(pred, label_scale)
                weights_snapshot = {k: v.detach().cpu().numpy().tolist()
                                    for k, v in model.state_dict().items()}
                del model
            else:
                Xtr = np.stack([set_features(zs[i], masks[i], ctx[i]) for i in np.where(tr)[0]])
                Xte = np.stack([set_features(zs[i], masks[i], ctx[i]) for i in np.where(te)[0]])
                ridge_model = fit_ridge(Xtr.reshape(-1, Xtr.shape[-1]), labels[tr].reshape(-1), alpha=1.0)
                pred = ridge_predict(Xte.reshape(-1, Xte.shape[-1]), ridge_model).reshape(len(np.where(te)[0]), -1)

            te_idx = np.where(te)[0]
            m = metrics(labels[te_idx].ravel(), pred.ravel())
            sizes = masks.sum(axis=2).astype(int)
            m["per_k_mae"] = per_k_mae(labels[te_idx], pred, sizes[te_idx])
            days_te = ctx[te_idx, 0].astype(int)
            sizes_te = sizes[te_idx]
            m["per_day"] = {}
            for day in sorted(set(days_te.tolist())):
                rows = np.flatnonzero(days_te == day)
                block = {}
                for k in (1, 2, 3):
                    mask_k = sizes_te[rows] == k
                    diff = np.abs(pred[rows] - labels[te_idx][rows])[mask_k]
                    block[f"K={k}"] = float(diff.mean())
                m["per_day"][f"day{day}"] = block
            m["selection"] = {str(i): selection_metrics(labels[i], losses[i], masks[i], pred[n])
                              for n, i in enumerate(te_idx)}
            m["seed"] = seed
            m["val_mae"] = best["mae"] if model_name != "ridge2" else None
            results["models"][model_name].append(m)
            if model_name != "ridge2":
                results["weights"][f"{model_name}_seed{seed}"] = weights_snapshot
            else:
                results["ridge_model"] = {"alpha": ridge_model["alpha"],
                                          "scale": ridge_model["scale"].tolist(),
                                          "w": ridge_model["w"].tolist()}
            print(f"{model_name:<9} seed={seed} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f}")

    per_day = {}
    for name, entries in results["models"].items():
        days = sorted({d for e in entries for d in e.get("per_day", {})})
        per_day[name] = {
            day: {k: float(np.mean([e["per_day"][day][k] for e in entries]))
                  for k in ("K=1", "K=2", "K=3")}
            for day in days
        }
    results["per_day"] = per_day

    results["seconds"] = round(time.time() - t0, 1)
    tag = qe_io.sha256_file(cache_path)[:8]
    dst = ROOT / "reports" / f"10_{dataset_tag}_sets_c2_{tag}.json"
    if dst.exists() and not args.force:
        print(f"已存在 {dst.name}；加 --force 覆盖", file=sys.stderr); return 1
    dst.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {dst.name}（{results['seconds']} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
