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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from qe import io as qe_io  # noqa: E402
from qe.sets_model import AdditiveSet, DeepSets  # noqa: E402


def load_cache(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {
        "labels": data["labels"].astype(np.float64),
        "losses": data["losses"].astype(np.float64),
        "masks": data["masks"].astype(bool),
        "z": data["z"].astype(np.float64),
        "ctx": data["ctx"].astype(np.float64),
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


def set_features(z: np.ndarray, masks: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    """每个集合一行：sum z_i、sum_{i<j}(z_i+z_j)、sum_{i<j}|z_i-z_j|，外加 ctx。"""
    n_sets, n_nodes, f = masks.shape[0], masks.shape[1], z.shape[1]
    out = np.zeros((n_sets, 3 * f + ctx.size), dtype=np.float64)
    zi = z[None, :, :] * masks[:, :, None]
    out[:, :f] = zi.sum(axis=1)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            pair = masks[:, i] & masks[:, j]
            if not pair.any():
                continue
            out[pair, f:2 * f] += z[i] + z[j]
            out[pair, 2 * f:3 * f] += np.abs(z[i] - z[j])
    out[:, 3 * f:] = ctx
    return out - out[0:1]  # 相对空集的差分，保证 Δf(∅)=0


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    n, d = X.shape
    A = X.T @ X + alpha * np.eye(d)
    return np.linalg.solve(A, X.T @ y)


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
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-contexts", type=int, default=8)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    import torch

    cfg = yaml.safe_load((ROOT / "configs/sets_c.yaml").read_text(encoding="utf-8"))
    cache_path = Path(args.cache) if args.cache else sorted((ROOT / "reports").glob("09_set_cache_full_*.npz"))[-1]
    data = load_cache(cache_path)
    labels, losses, masks, z, ctx = data["labels"], data["losses"], data["masks"], data["z"], data["ctx"]
    tr, va, te = split_by_day(ctx, cfg)
    # 特征标准化只用训练分区（每节点特征维度）
    z_mean = z[tr].mean(axis=(0, 1), keepdims=True)
    z_std = z[tr].std(axis=(0, 1), keepdims=True)
    z_std[z_std < 1e-8] = 1.0
    zs = (z - z_mean) / z_std
    label_scale = labels[tr].std() + 1e-8

    seeds = args.seed or [0, 1, 2]
    results = {"models": {}, "split": {"train": int(tr.sum()), "val": int(va.sum()), "eval": int(te.sum())},
               "cache": cache_path.name, "cache_sha256": qe_io.sha256_file(cache_path),
               "label_scale": float(label_scale), "label_scale_rule": "只除以训练段标准差，不减均值",
               "training": {"epochs": args.epochs, "batch_contexts": args.batch_contexts,
                            "lr": 1e-3, "hidden": 32, "seeds": seeds, "device": args.device},
               "code_identity": {
                   "script": qe_io.sha256_file(Path(__file__)),
                   "sets_model": qe_io.sha256_file(ROOT / "src/qe/sets_model.py"),
               },
               "weights": {}}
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
                        yy = torch.tensor(labels[idx] / label_scale, dtype=torch.float32, device=args.device)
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
                    val_mae = float(np.abs(pred * label_scale - labels[idx]).mean())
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
                pred = pred * label_scale
                weights_snapshot = {k: v.detach().cpu().numpy().tolist()
                                    for k, v in model.state_dict().items()}
                del model
            else:
                Xtr = np.stack([set_features(zs[i], masks[i], ctx[i]) for i in np.where(tr)[0]])
                Xte = np.stack([set_features(zs[i], masks[i], ctx[i]) for i in np.where(te)[0]])
                x_mean = Xtr.reshape(-1, Xtr.shape[-1]).mean(axis=0, keepdims=True)
                x_std = Xtr.reshape(-1, Xtr.shape[-1]).std(axis=0, keepdims=True)
                x_std[x_std < 1e-8] = 1.0
                w = ridge_fit((Xtr.reshape(-1, Xtr.shape[-1]) - x_mean) / x_std,
                              labels[tr].reshape(-1), alpha=1.0)
                pred = (((Xte.reshape(-1, Xte.shape[-1]) - x_mean) / x_std) @ w).reshape(len(np.where(te)[0]), -1)

            te_idx = np.where(te)[0]
            m = metrics(labels[te_idx].ravel(), pred.ravel())
            sizes = masks.sum(axis=2).astype(int)
            m["per_k_mae"] = per_k_mae(labels[te_idx], pred, sizes[te_idx])
            m["selection"] = {str(i): selection_metrics(labels[i], losses[i], masks[i], pred[n])
                              for n, i in enumerate(te_idx)}
            m["seed"] = seed
            m["val_mae"] = best["mae"] if model_name != "ridge2" else None
            results["models"][model_name].append(m)
            if model_name != "ridge2":
                results["weights"][f"{model_name}_seed{seed}"] = weights_snapshot
            print(f"{model_name:<9} seed={seed} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f}")

    results["seconds"] = round(time.time() - t0, 1)
    tag = qe_io.sha256_file(cache_path)[:8]
    dst = ROOT / "reports" / f"10_sets_c2_{tag}.json"
    if dst.exists() and not args.force:
        print(f"已存在 {dst.name}；加 --force 覆盖", file=sys.stderr); return 1
    dst.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {dst.name}（{results['seconds']} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
