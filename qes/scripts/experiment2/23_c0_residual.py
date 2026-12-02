"""C0 protocol dry-run: raw V1 features, fold preprocessing, residual interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.features import (  # noqa: E402
    build_quantum_features, fit_label_scale_train, fit_standardizer,
    load_cache, split_cache, unseen_combination_index,
)
from qe.quantum.experiment import context_vector  # noqa: E402
from qe.sets_model import DeepSets  # noqa: E402
import torch  # noqa: E402
import os  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def array_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def context_days(cache: dict) -> np.ndarray:
    return np.rint(cache["ctx"][:, 0]).astype(int)


def seen_nonempty(cache: dict, holdout_seed: int = 2026) -> np.ndarray:
    sizes = cache["masks"][0].sum(axis=1).astype(int)
    holdout = unseen_combination_index(cache["masks"], seed=holdout_seed, fraction=0.2)
    return (~holdout) & (sizes > 0)


def fold_indices(cache: dict, fold: dict) -> tuple[np.ndarray, np.ndarray]:
    days = context_days(cache)
    split = split_cache(cache["ctx"])
    fit = np.flatnonzero(np.isin(days, fold["fit_days"]) & split.train)
    pred = np.flatnonzero(np.isin(days, fold["predict_days"]) & split.train)
    if not len(fit) or not len(pred):
        raise ValueError(f"empty fold: {fold['id']}")
    return fit, pred


def fit_node_scaler(z: np.ndarray, fit_ctx: np.ndarray):
    """OOF M6 node-feature scaler: fit-day contexts only."""
    mean = z[fit_ctx].mean(axis=(0, 1), keepdims=True)
    std = z[fit_ctx].std(axis=(0, 1), keepdims=True)
    return mean, np.where(std < 1e-8, 1.0, std)


def fit_residual_feature_scaler(features: np.ndarray, train_ctx: np.ndarray, domain: np.ndarray):
    """Residual-head six-feature scaler: all 216 training contexts, seen+nonempty."""
    return fit_standardizer(features[train_ctx], keep_subsets=domain)


def residual_targets(labels: np.ndarray, base: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Raw-scale residual; unseen and empty-set entries are exactly zero."""
    out = np.asarray(labels, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    out[:, ~domain] = 0.0
    return out


def prepare_fold(cache, cfg, fold, seed):
    import numpy as np
    from qe.quantum.experiment import context_vector
    from qe.sets_model import DeepSets
    days = context_days(cache)
    split = split_cache(cache["ctx"])
    fit = np.flatnonzero(np.isin(days, fold["fit_days"]) & split.train)
    pred = np.flatnonzero(np.isin(days, fold["predict_days"]) & split.train)
    seen = ~unseen_combination_index(cache["masks"], seed=2026, fraction=0.2)
    domain = seen & (cache["masks"][0].sum(axis=1) > 0)
    z_mean = cache["z"][fit].mean(axis=(0, 1), keepdims=True)
    z_std = cache["z"][fit].std(axis=(0, 1), keepdims=True)
    z_std = np.where(z_std < 1e-8, 1.0, z_std)
    z = (cache["z"] - z_mean) / z_std
    scale = fit_label_scale_train(cache["labels"][fit], keep_subsets=seen)
    ctx = context_vector(cache["ctx"], cache["z"])
    return {"fit": fit, "pred": pred, "seen": seen, "domain": domain,
            "z": z, "z_mean": z_mean, "z_std": z_std, "ctx": ctx,
            "masks": cache["masks"], "labels": cache["labels"], "scale": float(scale)}


def _model_predict(model, data, idx):
    import torch
    z = data["z"][idx]
    c = data["ctx"][idx]
    m = torch.tensor(data["seen"][None, :].repeat(len(idx), axis=0), dtype=torch.bool)
    b, s = len(idx), int(data["seen"].sum())
    zz = torch.tensor(np.repeat(z[:, None, :, :], s, axis=1).reshape(b * s, 10, 16), dtype=torch.float64)
    cc = torch.tensor(np.repeat(c, s, axis=0), dtype=torch.float64)
    mm = torch.tensor(data["masks"][idx][:, data["seen"]].reshape(b * s, 10), dtype=torch.bool)
    with torch.no_grad():
        out = model(zz, cc, mm).numpy().reshape(b, s)
    # map seen predictions back to 176 candidates
    full = np.full((b, 176), np.nan)
    full[:, data["seen"]] = out
    return full


def build_identity(cfg_path, cfg, cache_path, data, seed, fold, epochs):
    return {
        "seed": int(seed), "fold": fold["id"],
        "fit_days": fold["fit_days"], "predict_days": fold["predict_days"],
        "cache_sha256": sha(cache_path),
        "graph_sha256": sha(ROOT / cfg["inputs"]["graph"]["path"]),
        "config_normalized_sha256": qe_io.sha256_file_normalized(cfg_path),
        "code_sha256": sha(ROOT / "scripts/experiment2/23_c0_residual.py"),
        "target_epochs": int(epochs),
        "torch_num_threads": 1,
        "deterministic_algorithms": True,
        "z_mean_sha256": array_sha(data["z_mean"]),
        "z_std_sha256": array_sha(data["z_std"]),
        "label_scale": data["scale"],
        "fit_contexts": int(len(data["fit"])),
        "predict_contexts": int(len(data["pred"])),
    }


def fit_oof(cfg_path: Path, seed: int, fold_id: str, epochs: int, resume: bool, stop_after: int | None):
    import torch, os, shutil
    from qe.sets_model import DeepSets
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cache_path = ROOT / cfg["inputs"]["cache"]["path"]
    cache = load_cache(cache_path)
    fold = next((f for f in cfg["folds"] if f["id"] == fold_id), None)
    if fold is None:
        raise SystemExit(f"unknown fold {fold_id}")
    data = prepare_fold(cache, cfg, fold, seed)
    root = ROOT / cfg["outputs"]["future_run_root"] / "oof" / f"seed{seed}"
    final = root / fold_id
    stage = root / f"{fold_id}.staging"
    identity = build_identity(cfg_path, cfg, cache_path, data, seed, fold, epochs)
    if final.exists():
        met = final / "metrics.json"
        if met.exists() and json.loads(met.read_text(encoding="utf-8")).get("completed"):
            done_epochs = int(json.loads(met.read_text(encoding="utf-8"))["epochs"])
            if done_epochs != int(epochs):
                raise SystemExit(f"completed target mismatch: {final} has {done_epochs}, requested {epochs}")
            print(json.dumps({"status": "already_complete", "path": str(final)}, ensure_ascii=False))
            return 0
        raise SystemExit(f"incomplete final dir exists: {final}")
    if stage.exists() and not resume:
        raise SystemExit(f"staging exists; use --resume: {stage}")
    if not stage.exists():
        stage.mkdir(parents=True)
        (stage / "identity.json").write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(stage / "preprocess.npz", z_mean=data["z_mean"], z_std=data["z_std"],
                            label_scale=data["scale"], seen=data["seen"])
        torch.manual_seed(seed)
        model = DeepSets(node_dim=16, ctx_dim=5, hidden=64).double()
        opt = torch.optim.Adam(model.parameters(), lr=0.0005, betas=(0.9, 0.999), eps=1e-8)
        start = 0
    else:
        if json.loads((stage / "identity.json").read_text(encoding="utf-8")) != identity:
            raise SystemExit("staging identity mismatch")
        payload = torch.load(stage / "last.pt", weights_only=False)
        model = DeepSets(node_dim=16, ctx_dim=5, hidden=64).double()
        model.load_state_dict(payload["model"]); opt = torch.optim.Adam(model.parameters(), lr=0.0005)
        opt.load_state_dict(payload["optimizer"]); start = int(payload["epoch"]) + 1
    seen_idx = np.flatnonzero(data["seen"])
    s = len(seen_idx)
    stop_at = min(epochs, start + stop_after) if stop_after else epochs
    t0 = __import__("time").perf_counter()
    for epoch in range(start, stop_at):
        model.train()
        order = np.random.default_rng(seed * 1000 + epoch).permutation(data["fit"])
        for j in range(0, len(order), 8):
            idx = order[j:j + 8]
            zz = torch.tensor(np.repeat(data["z"][idx][:, None, :, :], s, axis=1).reshape(-1, 10, 16), dtype=torch.float64)
            cc = torch.tensor(np.repeat(data["ctx"][idx], s, axis=0), dtype=torch.float64)
            mm = torch.tensor(data["masks"][idx][:, seen_idx].reshape(-1, 10), dtype=torch.bool)
            target = torch.tensor((data["labels"][idx][:, seen_idx] / data["scale"]).reshape(-1), dtype=torch.float64)
            pred = model(zz, cc, mm)
            loss = torch.mean((pred - target) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                    "identity": identity}, stage / "last.pt")
    done = stop_at >= epochs
    if done:
        # all 176 candidates, not only the 141 seen candidates
        b = len(data["pred"])
        all_idx = np.arange(176)
        z = data["z"][data["pred"]]
        c = data["ctx"][data["pred"]]
        zz = torch.tensor(np.repeat(z[:, None, :, :], 176, axis=1).reshape(b * 176, 10, 16), dtype=torch.float64)
        cc = torch.tensor(np.repeat(c, 176, axis=0), dtype=torch.float64)
        mm = torch.tensor(data["masks"][data["pred"]].reshape(b * 176, 10), dtype=torch.bool)
        with torch.no_grad():
            out = model(zz, cc, mm).numpy().reshape(b, 176)
        full = out * data["scale"]
        full[:, 0] = 0.0
        if not np.isfinite(full).all():
            raise SystemExit("non-finite base predictions")
        raw_labels = data["labels"][data["pred"]]
        domain = data["domain"]
        residual_raw_all = raw_labels - full
        residual_train = residual_raw_all.copy()
        residual_train[:, ~domain] = 0.0
        residual_train[:, 0] = 0.0
        np.savez_compressed(stage / "predictions.npz", base_raw=full, labels_raw=raw_labels,
                            residual_raw_all=residual_raw_all,
                            residual_train=residual_train, contexts=data["pred"],
                            days=context_days(cache)[data["pred"]], domain=domain)
        (stage / "model.pt").write_bytes((stage / "last.pt").read_bytes())
        met = {"completed": True, "epochs": epochs, "seed": seed, "fold": fold_id,
               "prediction_shape": list(full.shape), "base_finite": bool(np.isfinite(full).all()),
               "seconds": __import__("time").perf_counter() - t0,
               "prediction_sha256": sha(stage / "predictions.npz"),
               "checkpoint_sha256": sha(stage / "model.pt"),
               "preprocess_sha256": sha(stage / "preprocess.npz"),
               "identity_sha256": sha(stage / "identity.json"),
               "identity": identity}
        (stage / "metrics.json").write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
        if (stage / "progress.json").exists():
            (stage / "progress.json").unlink()
        shutil.move(str(stage), str(final))
        print(json.dumps(met, ensure_ascii=False, indent=2))
    else:
        (stage / "progress.json").write_text(json.dumps({"completed": False, "next_epoch": stop_at}, indent=2), encoding="utf-8")
        print(json.dumps({"status": "paused", "stage": str(stage), "next_epoch": stop_at}, ensure_ascii=False))
    return 0


def validate_fold(cfg_path: Path, seed: int, fold_id: str):
    import torch
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["inputs"]["cache"]["path"]
    cache = load_cache(cache_path)
    fold = next((f for f in cfg["folds"] if f["id"] == fold_id), None)
    if fold is None:
        raise SystemExit(f"unknown fold {fold_id}")
    data = prepare_fold(cache, cfg, fold, seed)
    d = ROOT / cfg["outputs"]["future_run_root"] / "oof" / f"seed{seed}" / fold_id
    met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    if not met.get("completed"):
        raise SystemExit(f"incomplete fold: {d}")
    expected = build_identity(cfg_path, cfg, cache_path, data, seed, fold, int(met["epochs"]))
    if met["identity"] != expected:
        raise SystemExit(f"fold identity mismatch: {d}")
    for key, fname in (("prediction_sha256", "predictions.npz"),
                       ("checkpoint_sha256", "model.pt"),
                       ("preprocess_sha256", "preprocess.npz"),
                       ("identity_sha256", "identity.json")):
        if sha(d / fname) != met[key]:
            raise SystemExit(f"{fname} sha mismatch: {d}")
    p = np.load(d / "predictions.npz")
    ctx = p["contexts"].astype(int)
    if not np.array_equal(ctx, data["pred"]):
        raise SystemExit(f"fold context order mismatch: {d}")
    if p["base_raw"].shape != (72, 176) or p["labels_raw"].shape != (72, 176):
        raise SystemExit(f"fold prediction shape mismatch: {d}")
    for key in ("base_raw", "labels_raw", "residual_raw_all", "residual_train"):
        if not np.isfinite(p[key]).all():
            raise SystemExit(f"non-finite {key}: {d}")
    if np.any(np.isin(ctx, np.flatnonzero(split_cache(cache["ctx"]).eval))):
        raise SystemExit(f"evaluation context in fold: {d}")
    if np.any(p["residual_train"][:, ~data["domain"]]):
        raise SystemExit(f"unseen residual leaked into training: {d}")
    if np.any(p["residual_train"][:, 0]):
        raise SystemExit(f"empty residual not zero: {d}")
    return {"path": str(d), "contexts": ctx, "base_raw": p["base_raw"],
            "labels_raw": p["labels_raw"], "residual_raw_all": p["residual_raw_all"],
            "residual_train": p["residual_train"], "domain": p["domain"],
            "metrics": met}


def assemble_oof(cfg_path: Path):
    import os
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out = ROOT / cfg["outputs"]["future_run_root"] / "oof"
    man_path = out / "oof_manifest.json"
    if man_path.exists():
        raise SystemExit("OOF manifest already exists; refusing overwrite")
    seeds = [int(s) for s in cfg["oof"]["seeds"]]
    folds = [f["id"] for f in cfg["folds"]]
    cache = load_cache(ROOT / cfg["inputs"]["cache"]["path"])
    train_ctx = np.flatnonzero(split_cache(cache["ctx"]).train)
    if len(train_ctx) != 216:
        raise SystemExit("training context count mismatch")
    arrays, runs = {}, {}
    for seed in seeds:
        base = np.full((216, 176), np.nan)
        labels = np.full((216, 176), np.nan)
        residual_raw_all = np.full((216, 176), np.nan)
        residual_train = np.full((216, 176), np.nan)
        seen_ctx = []
        for fold in folds:
            r = validate_fold(cfg_path, seed, fold)
            ctx = r["contexts"]
            if len(set(ctx.tolist())) != len(ctx) or np.any(np.isin(ctx, seen_ctx)):
                raise SystemExit(f"context overlap: seed{seed}/{fold}")
            rows = np.searchsorted(train_ctx, ctx)
            if np.any(rows >= len(train_ctx)) or not np.array_equal(train_ctx[rows], ctx):
                raise SystemExit(f"context not in training split: seed{seed}/{fold}")
            base[rows] = r["base_raw"]; labels[rows] = r["labels_raw"]
            residual_raw_all[rows] = r["residual_raw_all"]
            residual_train[rows] = r["residual_train"]
            seen_ctx.extend(ctx.tolist())
            runs[f"seed{seed}/{fold}"] = {
                "metrics_sha256": sha(ROOT / r["path"] / "metrics.json"),
                "predictions_sha256": sha(ROOT / r["path"] / "predictions.npz"),
                "checkpoint_sha256": sha(ROOT / r["path"] / "model.pt"),
                "preprocess_sha256": sha(ROOT / r["path"] / "preprocess.npz"),
                "identity_sha256": sha(ROOT / r["path"] / "identity.json"),
            }
        if len(seen_ctx) != 216 or not np.array_equal(np.sort(seen_ctx), np.sort(train_ctx)):
            raise SystemExit(f"OOF coverage failure for seed {seed}")
        for name, a in (("base_raw", base), ("labels_raw", labels),
                        ("residual_raw_all", residual_raw_all),
                        ("residual_train", residual_train)):
            if not np.isfinite(a).all():
                raise SystemExit(f"OOF non-finite {name} seed {seed}")
        arrays[f"seed{seed}"] = {"base_raw": base, "labels_raw": labels,
                                 "residual_raw_all": residual_raw_all,
                                 "residual_train": residual_train}
    out.mkdir(parents=True, exist_ok=True)
    for seed_key, a in arrays.items():
        tmp = out / f"oof_{seed_key}.tmp.npz"
        np.savez_compressed(tmp, **a)
        os.replace(tmp, out / f"oof_{seed_key}.npz")
    manifest = {"status": "oof_complete", "cache_sha256": sha(ROOT / cfg["inputs"]["cache"]["path"]),
                "graph_sha256": sha(ROOT / cfg["inputs"]["graph"]["path"]),
                "config_normalized_sha256": qe_io.sha256_file_normalized(cfg_path),
                "seeds": seeds, "folds": folds, "runs": runs,
                "oof_files": {s: sha(out / f"oof_{s}.npz") for s in arrays},
                "evaluation_labels_used": False, "evaluation_predictions_used": False}
    tmp = out / "oof_manifest.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, man_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/c0_residual.yaml")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--fit-oof", action="store_true")
    mode.add_argument("--assemble-oof", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", default="fold1")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after", type=int, default=None)
    args = ap.parse_args()
    if args.fit_oof:
        return fit_oof(ROOT / args.config, args.seed, args.fold, args.epochs, args.resume, args.stop_after)
    if args.assemble_oof:
        return assemble_oof(ROOT / args.config)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["inputs"]["cache"]["path"]
    graph = ROOT / cfg["inputs"]["graph"]["path"]
    if sha(cache_path) != cfg["inputs"]["cache"]["sha256"]:
        raise SystemExit("cache sha mismatch")
    if sha(graph) != cfg["inputs"]["graph"]["sha256"]:
        raise SystemExit("graph sha mismatch")
    man_path = ROOT / cfg["inputs"]["m6_source_manifest"]["path"]
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if sha(man_path) != cfg["inputs"]["m6_source_manifest"]["sha256"]:
        raise SystemExit("M6 source manifest sha mismatch")
    if man["selected"]["M6"]["candidate_hash"] != cfg["inputs"]["m6_source_manifest"]["candidate_hash"]:
        raise SystemExit("M6 candidate mismatch")
    for key, path in cfg["inputs"]["m6_source_manifest"]["checkpoints"].items():
        ck = ROOT / path
        seed = key[-1]
        if sha(ck) != man["selected"]["M6"]["runs"][seed]["checkpoint_sha256"]:
            raise SystemExit(f"M6 checkpoint mismatch: {key}")
    cache = load_cache(cache_path)
    features = build_quantum_features(cache["z"], cache["masks"])
    domain = seen_nonempty(cache)
    split = split_cache(cache["ctx"])
    train = np.flatnonzero(split.train)
    val = np.flatnonzero(split.val)
    eval_ctx = np.flatnonzero(split.eval)
    folds = []
    predict_days = []
    for f in cfg["folds"]:
        fit_ctx, pred_ctx = fold_indices(cache, f)
        z_mean, z_std = fit_node_scaler(cache["z"], fit_ctx)
        label_scale = fit_label_scale_train(cache["labels"][fit_ctx], keep_subsets=~unseen_combination_index(cache["masks"], seed=2026, fraction=0.2))
        folds.append({
            "id": f["id"], "fit_contexts": int(len(fit_ctx)),
            "predict_contexts": int(len(pred_ctx)),
            "predict_days": sorted(set(context_days(cache)[pred_ctx].tolist())),
            "node_z_mean_sha256": array_sha(z_mean),
            "node_z_std_sha256": array_sha(z_std),
            "label_scale": float(label_scale),
        })
        predict_days.extend(f["predict_days"])
    if sorted(predict_days) != list(range(6)):
        raise SystemExit("fold predict days do not cover 0-5 exactly once")
    residual_scaler = fit_residual_feature_scaler(features, train, domain)
    val_x = residual_scaler.transform(features[val])
    out = {
        "status": "c0_protocol_dry_run_no_training",
        "cache_sha256": sha(cache_path), "graph_sha256": sha(graph),
        "m6_manifest_sha256": sha(man_path),
        "m6_candidate_hash": man["selected"]["M6"]["candidate_hash"],
        "m6_checkpoints_verified": 3,
        "split_counts": {"train": int(len(train)), "validation": int(len(val)),
                         "evaluation": int(len(eval_ctx))},
        "seen_nonempty_candidates": int(domain.sum()),
        "folds": folds,
        "validation_feature_sha256": array_sha(val_x),
        "residual_feature_scaler_mean_sha256": array_sha(residual_scaler.mean),
        "residual_feature_scaler_std_sha256": array_sha(residual_scaler.std),
        "raw_feature_sha256": array_sha(features[np.concatenate([train, val])]),
        "feature_shape": list(features[np.concatenate([train, val])].shape),
        "feature_names": ["last_value_mean", "age_mean", "variability_mean",
                          "degree_mean", "k_over_3", "time_sin"],
        "evaluation_labels_used": False,
        "evaluation_predictions_used": False,
        "quantum_residual_training": "blocked_until_c0_approved",
        "config_normalized_sha256": qe_io.sha256_file_normalized(ROOT / args.config),
    }
    outdir = ROOT / cfg["outputs"]["dry_run_dir"]
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / "dry_run.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
