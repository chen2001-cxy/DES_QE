"""C0-P1: paired Ridge/MLP residual probes on frozen OOF residuals."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data, per_context_regret  # noqa: E402
from qe.quantum.features import (  # noqa: E402
    build_quantum_features, fit_standardizer, load_cache, split_cache,
)
from qe.quantum.train import build_model, predict_scores  # noqa: E402


def sha(p: Path) -> str:
    return sha256(p.read_bytes())


def sha256(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def load_c0():
    spec = importlib.util.spec_from_file_location("c0", ROOT / "scripts/experiment2/23_c0_residual.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ResidualMLP(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def val_metrics(pred, labels, data, val_idx, domain):
    out = {}
    for k in (1, 2, 3):
        idx = data.domains[k]["seen"]
        out[str(k)] = {"regret": float(np.mean(per_context_regret(pred, labels, idx))),
                       "mae": float(np.mean(np.abs(pred[:, idx] - labels[:, idx])))}
    out["mean_regret"] = float(np.mean([out[str(k)]["regret"] for k in (1, 2, 3)]))
    out["mae"] = float(np.mean(np.abs(pred - labels)))
    seen = np.unique(np.concatenate([data.domains[k]["seen"] for k in (1, 2, 3)]))
    out["seen_mae"] = float(np.mean(np.abs(pred[:, seen] - labels[:, seen])))
    return out


def fit_ridge(X, y, alpha):
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    w = np.linalg.solve(Xb.T @ Xb + alpha * np.eye(Xb.shape[1]), Xb.T @ y)
    return w


def ridge_predict(X, w):
    return np.concatenate([X, np.ones((len(X), 1))], axis=1) @ w


def eval_pred(base, residual, labels, data, days):
    corrected = base + residual
    base_m = val_metrics(base, labels, data, None, None)
    corr_m = val_metrics(corrected, labels, data, None, None)
    per_seed_delta = base_m["mean_regret"] - corr_m["mean_regret"]
    k_delta = {k: base_m[k]["regret"] - corr_m[k]["regret"] for k in ("1", "2", "3")}
    day_delta = {}
    for d in sorted(set(days.tolist())):
        mask = days == d
        day_delta[str(int(d))] = float(np.mean([
            np.mean(per_context_regret(base[mask], labels[mask], data.domains[k]["seen"]))
            - np.mean(per_context_regret(corrected[mask], labels[mask], data.domains[k]["seen"]))
            for k in (1, 2, 3)
        ]))
    return {"base": base_m, "probe": corr_m, "delta": per_seed_delta,
            "per_k_delta": k_delta, "per_day_delta": day_delta}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = load_c0()
    cfg_path = ROOT / "configs/experiment2/c0_residual.yaml"
    c = __import__("yaml").safe_load(cfg_path.read_text(encoding="utf-8"))
    cache_path = ROOT / c["inputs"]["cache"]["path"]
    cache = load_cache(cache_path)
    data = load_experiment_data(cache_path, holdout_seed=2026)
    split = split_cache(cache["ctx"])
    train_idx = np.flatnonzero(split.train)
    val_idx = np.flatnonzero(split.val)
    days = np.rint(data.ctx[val_idx, 0] * 11).astype(int)
    labels = data.labels[val_idx]
    domain = cfg.seen_nonempty(cache)
    features = build_quantum_features(cache["z"], cache["masks"])
    scaler = fit_standardizer(features[train_idx], keep_subsets=domain)
    Xtr = scaler.transform(features[train_idx])
    Xva = scaler.transform(features[val_idx])
    # frozen M6 validation base, one checkpoint per seed
    man = json.loads((ROOT / "reports/experiment2/selection_manifest.json").read_text(encoding="utf-8"))
    base_val = {}
    for seed in (0, 1, 2):
        run = man["selected"]["M6"]["runs"][str(seed)]
        ck = ROOT / "runs/experiment2" / run["run_id"] / "checkpoint.pt"
        if sha(ck) != run["checkpoint_sha256"]:
            raise SystemExit(f"M6 checkpoint mismatch {seed}")
        model = build_model("M6", hidden=64).double()
        model.load_state_dict(torch.load(ck, weights_only=False))
        model.eval()
        base_val[seed] = predict_scores("M6", model, data, val_idx, np.arange(176)) * data.label_scale
    # OOF residuals, seed-paired
    residuals = {}
    for seed in (0, 1, 2):
        d = np.load(ROOT / f"runs/experiment2/c0/oof/oof_seed{seed}.npz")
        if d["residual_train"].shape != (216, 176):
            raise SystemExit("OOF shape mismatch")
        if np.any(d["residual_train"][:, ~domain]):
            raise SystemExit("unseen residual leakage")
        residuals[seed] = d["residual_train"]
    # Ridge: alpha selected on three-seed mean validation regret; same alpha all seeds
    ridge_by_alpha = {}
    for alpha in c["classic_probe"]["ridge_alphas"]:
        per_seed = {}
        for seed in (0, 1, 2):
            X = Xtr[:, domain].reshape(-1, 6)
            y = residuals[seed][:, domain].reshape(-1)
            w = fit_ridge(X, y, alpha)
            pred_res = np.zeros((len(val_idx), 176))
            pred_res[:, domain] = ridge_predict(Xva[:, domain].reshape(-1, 6), w).reshape(len(val_idx), -1)
            per_seed[seed] = eval_pred(base_val[seed], pred_res, labels, data, days)
        ridge_by_alpha[alpha] = per_seed
    alpha_rank = sorted(ridge_by_alpha, key=lambda a: (np.mean([ridge_by_alpha[a][s]["probe"]["mean_regret"] for s in (0, 1, 2)]), a))
    alpha = alpha_rank[0]
    ridge = ridge_by_alpha[alpha]
    ridge_models = {}
    ridge_res = {}
    for seed in (0, 1, 2):
        X = Xtr[:, domain].reshape(-1, 6)
        y = residuals[seed][:, domain].reshape(-1)
        w = fit_ridge(X, y, alpha)
        pred_res = np.zeros((len(val_idx), 176))
        pred_res[:, domain] = ridge_predict(Xva[:, domain].reshape(-1, 6), w).reshape(len(val_idx), -1)
        ridge_models[seed] = w
        ridge_res[seed] = pred_res
    # MLP: fixed shared config, paired seed; checkpoint by validation seen regret
    mlp_by_seed = {}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        model = ResidualMLP(hidden=32).double()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        X = Xtr[:, domain].reshape(-1, 6)
        y = residuals[seed][:, domain].reshape(-1)
        best = None; best_reg = float("inf"); best_mae = float("inf"); stale = 0; sticky_epoch = 0
        for epoch in range(150):
            model.train()
            order = np.random.default_rng(seed * 1000 + epoch).permutation(len(X))
            for j in range(0, len(order), 512):
                ids = order[j:j + 512]
                xb = torch.tensor(X[ids], dtype=torch.float64)
                yb = torch.tensor(y[ids], dtype=torch.float64)
                loss = torch.mean((model(xb) - yb) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                res = model(torch.tensor(Xva[:, domain].reshape(-1, 6), dtype=torch.float64)).numpy().reshape(len(val_idx), -1)
            pred_res = np.zeros((len(val_idx), 176)); pred_res[:, domain] = res
            met = eval_pred(base_val[seed], pred_res, labels, data, days)["probe"]
            if met["mean_regret"] < best_reg - 1e-6 or (abs(met["mean_regret"] - best_reg) <= 1e-6 and met["seen_mae"] < best_mae):
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_reg = met["mean_regret"]; best_mae = met["seen_mae"]; sticky_epoch = epoch; stale = 0
            else:
                stale += 1
                if stale >= 15:
                    break
        model.load_state_dict(best)
        model.eval()
        with torch.no_grad():
            res = model(torch.tensor(Xva[:, domain].reshape(-1, 6), dtype=torch.float64)).numpy().reshape(len(val_idx), -1)
        pred_res = np.zeros((len(val_idx), 176)); pred_res[:, domain] = res
        mlp_by_seed[seed] = eval_pred(base_val[seed], pred_res, labels, data, days)
        mlp_by_seed[seed]["epochs_ran"] = epoch + 1
        mlp_by_seed[seed]["best_epoch"] = int(sticky_epoch)
        mlp_by_seed[seed]["_pred"] = pred_res
        mlp_by_seed[seed]["_state"] = best
    # select best probe family by three-seed mean probe regret
    ridge_mean = float(np.mean([ridge[s]["probe"]["mean_regret"] for s in (0, 1, 2)]))
    mlp_mean = float(np.mean([mlp_by_seed[s]["probe"]["mean_regret"] for s in (0, 1, 2)]))
    primary = "ridge" if ridge_mean <= mlp_mean else "mlp"
    chosen = ridge if primary == "ridge" else mlp_by_seed
    base_mean = float(np.mean([chosen[s]["base"]["mean_regret"] for s in (0, 1, 2)]))
    delta = float(np.mean([chosen[s]["delta"] for s in (0, 1, 2)]))
    positive_seeds = int(sum(chosen[s]["delta"] > 0 for s in (0, 1, 2)))
    positive_k = int(sum(np.mean([chosen[s]["per_k_delta"][k] for s in (0, 1, 2)]) > 0 for k in ("1", "2", "3")))
    positive_days = int(sum(np.mean([chosen[s]["per_day_delta"][k] for s in (0, 1, 2)]) > 0 for k in chosen[0]["per_day_delta"]))
    gate = {"branch": "A" if base_mean >= 0.005 else "B_low_regret_ceiling",
            "absolute_ok": delta >= 0.005, "relative_ok": delta / base_mean >= 0.05 if base_mean else False,
            "seed_ok": positive_seeds >= 2, "k_ok": positive_k >= 2, "day_ok": positive_days >= 2}
    gate["passed"] = all(gate[k] for k in ("absolute_ok", "relative_ok", "seed_ok", "k_ok", "day_ok")) and base_mean >= 0.005
    outdir = ROOT / "runs/experiment2/c0/probe"
    outdir.mkdir(parents=True, exist_ok=True)
    preds = {}
    for seed in (0, 1, 2):
        pred_res = ridge_res[seed]
        np.savez_compressed(outdir / f"ridge_seed{seed}.npz", w=ridge_models[seed], alpha=alpha,
                            residual=pred_res, contexts=val_idx)
        torch.save({"state": mlp_by_seed[seed]["_state"], "seed": seed}, outdir / f"mlp_seed{seed}.pt")
        preds[seed] = {"base": base_val[seed], "ridge": base_val[seed] + pred_res,
                       "mlp": base_val[seed] + mlp_by_seed[seed]["_pred"],
                       "labels": labels, "contexts": val_idx, "days": days}
        np.savez_compressed(outdir / f"predictions_seed{seed}.npz", **preds[seed])
        mlp_by_seed[seed].pop("_pred", None); mlp_by_seed[seed].pop("_state", None)
    summary = {"status": "c0_probe_complete_no_eval", "primary_probe": primary,
               "base_mean_regret_seen": base_mean, "probe_mean_regret_seen": float(np.mean([chosen[s]["probe"]["mean_regret"] for s in (0, 1, 2)])),
               "delta_R": delta, "positive_seeds": positive_seeds, "positive_k": positive_k,
               "positive_days": positive_days, "ridge_alpha": alpha, "ridge": ridge,
               "mlp": mlp_by_seed, "gate": gate,
               "evaluation_labels_used": False, "evaluation_predictions_used": False,
               "oof_manifest_sha256": sha(ROOT / "runs/experiment2/c0/oof/oof_manifest.json"),
               "probe_dir": str(outdir),
               "probe_files": {f.name: sha(f) for f in outdir.iterdir() if f.is_file()}}
    out = ROOT / "reports/experiment2/c0/probe_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("ridge", "mlp")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
