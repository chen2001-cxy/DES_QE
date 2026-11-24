"""Training helpers for experiment 2 PQC V1."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from qe.quantum.classical import SameInputMLP
from qe.quantum.experiment import ExperimentData, mean_regret, regret_by_k
from qe.quantum.pqc import PQCConfig, PQCSetModel
from qe.set_ridge import fit_ridge, predict as ridge_predict, set_features
from qe.sets_model import AdditiveSet, DeepSets


def build_model(model_id: str, hidden: int = 32, init_scale: float = 0.01):
    if model_id in ("M1", "M2"):
        return PQCSetModel(PQCConfig(ring=(model_id == "M1"), init_scale=init_scale))
    if model_id == "M3":
        return SameInputMLP(hidden=hidden).double()
    if model_id == "M4":
        return AdditiveSet(node_dim=16, ctx_dim=5, hidden=hidden).double()
    if model_id == "M6":
        return DeepSets(node_dim=16, ctx_dim=5, hidden=hidden).double()
    raise ValueError(f"unsupported neural model {model_id}")


def _tensor(a, dtype=torch.float64):
    return torch.tensor(a, dtype=dtype)


def predict_scores(model_id: str, model, data: ExperimentData, context_idx: np.ndarray, subset_idx: np.ndarray) -> np.ndarray:
    """Predict (B, S) scores for selected contexts and subsets."""
    b = len(context_idx)
    s = len(subset_idx)
    if model_id in ("M1", "M2", "M3"):
        x = data.qfeatures[context_idx][:, subset_idx, :].reshape(-1, 6)
        empty = np.repeat(data.qempty[context_idx], s, axis=0)
        with torch.no_grad():
            return model(_tensor(x), _tensor(empty)).reshape(b, s).numpy()
    z = np.repeat(data.z[context_idx][:, None, :, :], s, axis=1).reshape(b * s, 10, 16)
    c = np.repeat(data.ctx[context_idx], s, axis=0)
    m = data.masks[context_idx][:, subset_idx, :].reshape(b * s, 10)
    with torch.no_grad():
        return model(_tensor(z), _tensor(c), torch.tensor(m, dtype=torch.bool)).reshape(b, s).numpy()


def train_neural(
    model_id: str,
    data: ExperimentData,
    *,
    seed: int,
    epochs: int,
    batch_contexts: int = 8,
    lr: float = 1e-3,
    hidden: int = 32,
    init_scale: float = 0.01,
    patience: int = 15,
    min_delta: float = 1e-6,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 17)
    model = build_model(model_id, hidden=hidden, init_scale=init_scale)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    train_idx = np.flatnonzero(data.split.train)
    val_idx = np.flatnonzero(data.split.val)
    seen_idx = np.flatnonzero(data.seen)
    y_all = data.labels / data.label_scale
    best = None
    best_score = float("inf")
    bad = 0
    history = []

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = rng.permutation(train_idx)
        for start in range(0, len(order), batch_contexts):
            ctx_idx = order[start:start + batch_contexts]
            if model_id in ("M1", "M2", "M3"):
                x = data.qfeatures[ctx_idx][:, seen_idx, :].reshape(-1, 6)
                empty = np.repeat(data.qempty[ctx_idx], len(seen_idx), axis=0)
                pred = model(_tensor(x), _tensor(empty)).reshape(len(ctx_idx), len(seen_idx))
            else:
                b = len(ctx_idx); s = len(seen_idx)
                z = np.repeat(data.z[ctx_idx][:, None, :, :], s, axis=1).reshape(b * s, 10, 16)
                c = np.repeat(data.ctx[ctx_idx], s, axis=0)
                m = data.masks[ctx_idx][:, seen_idx, :].reshape(b * s, 10)
                pred = model(_tensor(z), _tensor(c), torch.tensor(m, dtype=torch.bool)).reshape(b, s)
            target = _tensor(y_all[ctx_idx][:, seen_idx])
            loss = torch.mean((pred - target) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        val_pred = predict_scores(model_id, model, data, val_idx, np.arange(176)) * data.label_scale
        score = mean_regret(val_pred, data.labels[val_idx], data.domains, "seen")
        history.append({"epoch": epoch, "seconds": time.perf_counter() - epoch_start,
                        "val_regret": score, "train_loss": float(loss.item())})
        if score < best_score - min_delta:
            best_score = score
            best = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best is not None:
        model.load_state_dict(best)
    return model, {"best_val_regret": best_score, "history": history}


def fit_ridge_model(data: ExperimentData, alpha: float):
    train_idx = np.flatnonzero(data.split.train)
    seen_idx = np.flatnonzero(data.seen)
    X = np.stack([set_features(data.z[i], data.masks[i], data.ctx[i]) for i in train_idx])
    y = (data.labels[train_idx] / data.label_scale)[:, seen_idx]
    X = X[:, seen_idx, :]
    model = fit_ridge(X.reshape(-1, X.shape[-1]), y.reshape(-1), alpha=alpha)
    return model


def predict_ridge(model, data: ExperimentData, context_idx: np.ndarray) -> np.ndarray:
    X = np.stack([set_features(data.z[i], data.masks[i], data.ctx[i]) for i in context_idx])
    return ridge_predict(X.reshape(-1, X.shape[-1]), model).reshape(len(context_idx), 176)


def validation_regret(data: ExperimentData, pred: np.ndarray) -> float:
    return mean_regret(pred, data.labels[np.flatnonzero(data.split.val)], data.domains, "seen")


def evaluate_predictions(data: ExperimentData, pred: np.ndarray, context_idx: np.ndarray, *, scaled: bool = True) -> dict:
    if scaled:
        pred = pred * data.label_scale
    labels = data.labels[context_idx]
    out = {"regret_full": regret_by_k(pred, labels, data.domains, "full"),
           "regret_seen": regret_by_k(pred, labels, data.domains, "seen"),
           "regret_unseen": regret_by_k(pred, labels, data.domains, "unseen"),
           "mae": float(np.mean(np.abs(pred - labels)))}
    out["rmse"] = float(np.sqrt(np.mean((pred - labels) ** 2)))
    return out
