"""A2-2 resumable training-chain pilot; does not run the full 48-run grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.a2_structure import (  # noqa: E402
    MLPHead, PQCHead, StructureEncoder, array_sha256, fit_latent_standardizer,
    load_structure_data,
)
from qe.quantum.experiment import per_context_regret  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batch(sd, contexts, seen):
    return (torch.tensor(sd.x_pool[contexts], dtype=torch.float64),
            torch.tensor(sd.masks[contexts][:, seen], dtype=torch.bool),
            torch.tensor(sd.node_index[contexts], dtype=torch.long),
            torch.tensor(sd.a_pool[sd.pool_index[contexts]], dtype=torch.float64),
            torch.tensor(sd.d_pool[sd.pool_index[contexts]], dtype=torch.float64),
            torch.tensor(sd.ctx[contexts], dtype=torch.float64),
            torch.tensor(sd.labels[contexts][:, seen], dtype=torch.float64))


def seen_index(data) -> np.ndarray:
    idx = np.zeros(pred_width := 176, dtype=bool)
    for k in (1, 2, 3):
        idx[data.domains[k]["seen"]] = True
    return idx


def regret_metrics(pred, labels, data):
    seen = seen_index(data)
    scale = float(getattr(data, "label_scale", 1.0))
    pred = np.asarray(pred, dtype=np.float64) * scale
    labels = np.asarray(labels, dtype=np.float64) * scale
    regs = [per_context_regret(pred, labels, data.domains[k]["seen"]) for k in (1, 2, 3)]
    # Selection MAE is also restricted to seen combinations, in raw utility units.
    return {"regret": float(np.mean(regs)),
            "mae": float(np.mean(np.abs(pred[:, seen] - labels[:, seen])))}


def save_ckpt(path: Path, payload):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_json(path: Path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def identity_of(cfg, kind, seed, lr, init_scale=None, extra=None):
    from qe import io as qe_io
    payload = {
        "kind": kind, "seed": int(seed), "lr": float(lr),
        "init_scale": None if init_scale is None else float(init_scale),
        "cache_sha256": sha(ROOT / cfg["data"]["cache"]),
        "graph_sha256": sha(ROOT / cfg["data"]["graph"]),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "extra": extra or {},
    }
    return payload


def prepare_run(outdir: Path, identity: dict, resume: bool) -> bool:
    """Return True if this run is already complete."""
    idpath = outdir / "identity.json"
    metpath = outdir / "metrics.json"
    if outdir.exists():
        if not resume:
            raise SystemExit(f"refusing existing run without --resume: {outdir}")
        if not idpath.exists():
            raise SystemExit(f"existing run has no identity: {outdir}")
        if json.loads(idpath.read_text(encoding="utf-8")) != identity:
            raise SystemExit(f"run identity mismatch: {outdir}")
        if metpath.exists():
            met = json.loads(metpath.read_text(encoding="utf-8"))
            if met.get("completed"):
                for fld, fname in (("best_sha256", "best.pt"), ("last_sha256", "last.pt")):
                    if fld in met and sha(outdir / fname) != met[fld]:
                        raise SystemExit(f"completed run checkpoint hash mismatch: {outdir / fname}")
                return True
        return False
    outdir.mkdir(parents=True)
    save_json(idpath, identity)
    return False


def load_encoder_best(outdir: Path):
    payload = torch.load(outdir / "best.pt", weights_only=False)
    enc = StructureEncoder().double(); enc.load_state_dict(payload["encoder"])
    enc.eval().requires_grad_(False)
    return enc, payload


def training_end(start: int, requested: int, target: int) -> int:
    """Hard cap for any recovered segment."""
    return min(int(start) + max(0, int(requested)), int(target))


def train_encoder_segment(sd, cfg, lr, seed, epochs, outdir, resume=False, identity=None, target_epochs=3):
    if identity is not None and prepare_run(outdir, identity, resume):
        enc, payload = load_encoder_best(outdir)
        return {"encoder": enc, "aux": None, "history": payload["history"],
                "best": payload["best"], "seconds": 0.0}
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    enc = StructureEncoder().double()
    aux = MLPHead().double()
    opt = torch.optim.Adam(list(enc.parameters()) + list(aux.parameters()), lr=lr,
                           betas=tuple(cfg["optimizer"]["betas"]),
                           eps=float(cfg["optimizer"]["eps"]))
    start = 0; history = []; best = None
    ckpt = outdir / "last.pt"
    if resume and ckpt.exists():
        payload = torch.load(ckpt, weights_only=False)
        enc.load_state_dict(payload["encoder"]); aux.load_state_dict(payload["aux"])
        opt.load_state_dict(payload["opt"]); start = payload["epoch"] + 1
        history = payload["history"]
        stale = payload.get("stale", 0)
        best = torch.load(outdir / "best.pt", weights_only=False)["best"] if (outdir / "best.pt").exists() else None
    seen = sd.data.seen
    train = np.flatnonzero(sd.data.split.train)
    val = np.flatnonzero(sd.data.split.val)
    allmask = np.ones_like(seen)
    t0 = time.perf_counter()
    patience = int(cfg["encoder"].get("early_stopping_patience", 10**9))
    min_delta = float(cfg["encoder"].get("early_stopping_min_delta", 0.0))
    if 'stale' not in locals():
        stale = 0
    if start >= int(target_epochs):
        stop_reason = "target_reached"
    else:
        stop_reason = "max_epochs"
        for epoch in range(start, training_end(start, epochs, target_epochs)):
            rng = np.random.default_rng(seed * 1000 + epoch)
            order = rng.permutation(train)
            for j in range(0, len(order), int(cfg["encoder"]["batch_contexts"])):
                idx = order[j:j + int(cfg["encoder"]["batch_contexts"])]
                x, m, ni, a, d, c, y = batch(sd, idx, seen)
                z, _ = enc(x, m, ni, a, d, c)
                z0, _ = enc(x, torch.zeros_like(m), ni, a, d, c)
                loss = torch.mean((aux(z, z0[:, :1, :]) - y) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                x, m, ni, a, d, c, y = batch(sd, val, allmask)
                z, _ = enc(x, m, ni, a, d, c)
                z0, _ = enc(x, torch.zeros_like(m), ni, a, d, c)
                pred = aux(z, z0[:, :1, :])
                met = regret_metrics(pred.numpy(), y.numpy(), sd.data)
            history.append({"epoch": epoch, **met})
            improved = best is None or met["regret"] < best["regret"] - min_delta
            if not improved and best is not None and abs(met["regret"] - best["regret"]) <= min_delta:
                improved = met["mae"] < best["mae"]
            if improved:
                best = {"epoch": epoch, **met}
                stale = 0
                save_ckpt(outdir / "best.pt", {"encoder": enc.state_dict(), "aux": aux.state_dict(),
                                               "opt": opt.state_dict(), "epoch": epoch,
                                               "history": history, "best": best, "stale": stale})
            else:
                stale += 1
            save_ckpt(ckpt, {"encoder": enc.state_dict(), "aux": aux.state_dict(),
                             "opt": opt.state_dict(), "epoch": epoch,
                             "history": history, "best": best, "stale": stale})
            if stale >= patience:
                stop_reason = "patience"
                break
    done = stop_reason in ("patience", "target_reached") or history[-1]["epoch"] + 1 >= int(target_epochs)
    save_json(outdir / "metrics.json", {"completed_epochs": history[-1]["epoch"] + 1,
                                        "completed": done, "stop_reason": stop_reason,
                                        "history": history, "best": best,
                                        "best_sha256": sha(outdir / "best.pt"),
                                        "last_sha256": sha(outdir / "last.pt"),
                                        "seconds": time.perf_counter() - t0})
    return {"encoder": enc, "aux": aux, "history": history, "best": best,
            "seconds": time.perf_counter() - t0}


def encode(sd, enc, contexts, seen):
    arr_z, arr_z0, arr_y = [], [], []
    for j in range(0, len(contexts), 8):
        idx = contexts[j:j + 8]
        x, m, ni, a, d, c, y = batch(sd, idx, seen)
        with torch.no_grad():
            z, _ = enc(x, m, ni, a, d, c)
            z0, _ = enc(x, torch.zeros_like(m), ni, a, d, c)
        arr_z.append(z); arr_z0.append(z0); arr_y.append(y)
    return torch.cat(arr_z), torch.cat(arr_z0), torch.cat(arr_y)


def train_head_segment(sd, cfg, model, x_train, y_train, empty, x_val, y_val,
                       seed, epochs, outdir, resume=False, lr=1e-3, identity=None, target_epochs=3):
    if identity is not None and prepare_run(outdir, identity, resume):
        return model, [], {"completed": True}
    outdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr), betas=tuple(cfg["optimizer"]["betas"]),
                           eps=float(cfg["optimizer"]["eps"]))
    start = 0; history = []; best = None
    ckpt = outdir / "last.pt"
    if resume and ckpt.exists():
        payload = torch.load(ckpt, weights_only=False)
        model.load_state_dict(payload["model"]); opt.load_state_dict(payload["opt"])
        start = payload["epoch"] + 1; history = payload["history"]
        stale = payload.get("stale", 0)
        best = torch.load(outdir / "best.pt", weights_only=False)["best"] if (outdir / "best.pt").exists() else None
    n = x_train.shape[0] * x_train.shape[1]
    xf = x_train.reshape(n, 6).numpy(); yf = y_train.reshape(-1).numpy()
    ef = empty[0].reshape(1, 6).repeat(n, 1)
    tv = x_val.shape[0] * x_val.shape[1]
    xvf = x_val.reshape(tv, 6); yvf = y_val.reshape(tv)
    ev = empty[0].reshape(1, 6).repeat(tv, 1)
    t0 = time.perf_counter()
    patience = int(cfg["heads"].get("early_stopping_patience", 10**9))
    min_delta = float(cfg["heads"].get("early_stopping_min_delta", 0.0))
    if 'stale' not in locals():
        stale = 0
    if start >= int(target_epochs):
        stop_reason = "target_reached"
    else:
        stop_reason = "max_epochs"
        for epoch in range(start, training_end(start, epochs, target_epochs)):
            order = np.random.default_rng(seed * 1000 + epoch).permutation(n)
            for j in range(0, n, 512):
                ids = order[j:j + 512]
                xb = torch.tensor(xf[ids], dtype=torch.float64).unsqueeze(1)
                eb = torch.tensor(ef[ids], dtype=torch.float64).unsqueeze(1)
                yb = torch.tensor(yf[ids], dtype=torch.float64)
                pred = model(xb, eb).squeeze(1)
                assert pred.shape == yb.shape
                loss = torch.mean((pred - yb) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                xb = xvf.unsqueeze(1); eb = ev.unsqueeze(1)
                pred = model(torch.tensor(xb, dtype=torch.float64),
                             torch.tensor(eb, dtype=torch.float64)).squeeze(1)
                met = regret_metrics(pred.numpy().reshape(x_val.shape[0], -1),
                                     y_val.numpy(), sd.data)
            history.append({"epoch": epoch, **met})
            improved = best is None or met["regret"] < best["regret"] - min_delta
            if not improved and best is not None and abs(met["regret"] - best["regret"]) <= min_delta:
                improved = met["mae"] < best["mae"]
            if improved:
                best = {"epoch": epoch, **met}
                stale = 0
                save_ckpt(outdir / "best.pt", {"model": model.state_dict(), "opt": opt.state_dict(),
                                               "epoch": epoch, "history": history, "best": best})
            else:
                stale += 1
            save_ckpt(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(),
                             "epoch": epoch, "history": history, "best": best, "stale": stale})
            if stale >= patience:
                stop_reason = "patience"
                break
    done = stop_reason in ("patience", "target_reached") or history[-1]["epoch"] + 1 >= int(target_epochs)
    save_json(outdir / "metrics.json", {"completed_epochs": history[-1]["epoch"] + 1,
                                        "completed": done, "stop_reason": stop_reason,
                                        "history": history, "best": best,
                                        "best_sha256": sha(outdir / "best.pt"),
                                        "last_sha256": sha(outdir / "last.pt"),
                                        "seconds": time.perf_counter() - t0})
    return model, history, best


def _make_rep(sd, out, best_enc):
    seen = sd.data.seen
    train = np.flatnonzero(sd.data.split.train)
    val = np.flatnonzero(sd.data.split.val)
    ztr, z0tr, ytr = encode(sd, best_enc, train, seen)
    zva, z0va, yva = encode(sd, best_enc, val, np.ones_like(seen))
    nonempty = torch.tensor(sd.masks[train][:, seen].sum(axis=2) > 0)
    scaler = fit_latent_standardizer(ztr.numpy(), nonempty.numpy())
    ztr_s = torch.tensor(scaler.transform(ztr.numpy()), dtype=torch.float64)
    zva_s = torch.tensor(scaler.transform(zva.numpy()), dtype=torch.float64)
    empty = torch.tensor(scaler.empty(1), dtype=torch.float64)
    return ztr_s, ytr, zva_s, yva, empty, ztr_s, scaler


def _pair_models(cfg, out):
    pair = {"E-PQC-C": PQCHead(ring=True, init_scale=0.005).double(),
            "E-PQC-0": PQCHead(ring=False, init_scale=0.005).double()}
    pair["E-PQC-0"].load_state_dict(pair["E-PQC-C"].state_dict())
    return pair


def start(cfg, sd):
    out = ROOT / "reports/experiment2/a2/chain_pilot"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}; use --pilot-resume")
    out.mkdir(parents=True)
    eid = identity_of(cfg, "encoder", 0, 5e-4)
    train_encoder_segment(sd, cfg, 5e-4, 0, 2, out / "encoder", resume=False, identity=eid, target_epochs=3)
    save_json(out / "stage.json", {"stage": "start", "completed": False})
    print(json.dumps({"stage": "start", "out": str(out)}, ensure_ascii=False, indent=2))


def resume(cfg, sd):
    out = ROOT / "reports/experiment2/a2/chain_pilot"
    if not out.exists():
        raise SystemExit("pilot start output missing")
    eid = identity_of(cfg, "encoder", 0, 5e-4)
    train_encoder_segment(sd, cfg, 5e-4, 0, 1, out / "encoder", resume=True, identity=eid, target_epochs=3)
    best_enc, _ = load_encoder_best(out / "encoder")
    ztr_s, ytr, zva_s, yva, empty, _, scaler = _make_rep(sd, out, best_enc)
    np.savez_compressed(out / "representation.npz",
                        train=ztr_s.numpy(), y_train=ytr.numpy(),
                        val=zva_s.numpy(), y_val=yva.numpy(),
                        empty=empty.numpy(), mean=scaler.mean, std=scaler.std)
    pair = _pair_models(cfg, out)
    for arm, model in pair.items():
        pid = identity_of(cfg, arm, 0, 5e-4, init_scale=0.005)
        train_head_segment(sd, cfg, model, ztr_s, ytr, empty, zva_s, yva,
                           0, 2, out / arm, resume=False, lr=5e-4, identity=pid, target_epochs=3)
    save_json(out / "stage.json", {"stage": "resume", "completed": False})
    print(json.dumps({"stage": "resume", "out": str(out)}, ensure_ascii=False, indent=2))


def pair_resume(cfg, sd):
    out = ROOT / "reports/experiment2/a2/chain_pilot"
    data = np.load(out / "representation.npz")
    ztr_s = torch.tensor(data["train"], dtype=torch.float64)
    ytr = torch.tensor(data["y_train"], dtype=torch.float64)
    zva_s = torch.tensor(data["val"], dtype=torch.float64)
    yva = torch.tensor(data["y_val"], dtype=torch.float64)
    empty = torch.tensor(data["empty"], dtype=torch.float64)
    pair = _pair_models(cfg, out)
    for arm, model in pair.items():
        pid = identity_of(cfg, arm, 0, 5e-4, init_scale=0.005)
        train_head_segment(sd, cfg, model, ztr_s, ytr, empty, zva_s, yva,
                           0, 1, out / arm, resume=True, lr=5e-4, identity=pid, target_epochs=3)
    report = {
        "status": "cross_process_resume_pilot_no_eval",
        "encoder": {"best": torch.load(out / "encoder/best.pt", weights_only=False)["best"],
                    "checkpoint_sha256": sha(out / "encoder/best.pt")},
        "representation": {"shape": list(ztr_s.shape), "hash": array_sha256(ztr_s.numpy())},
        "pair": {"checkpoints": {arm: sha(out / arm / "best.pt") for arm in pair}},
        "eval_used": False,
    }
    save_json(out / "pilot.json", report)
    save_json(out / "stage.json", {"stage": "pair_resume", "completed": True})
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/a2_formal.yaml")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot-start", action="store_true")
    mode.add_argument("--pilot-resume", action="store_true")
    mode.add_argument("--pilot-pair-resume", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if cfg["data"]["evaluation_closed"] is not True:
        raise SystemExit("evaluation must stay closed")
    torch.set_num_threads(int(cfg["runtime"]["torch_num_threads"]))
    torch.use_deterministic_algorithms(True)
    sd = load_structure_data(ROOT / cfg["data"]["cache"], ROOT / cfg["data"]["graph"])
    if args.pilot_start:
        start(cfg, sd)
    elif args.pilot_resume:
        resume(cfg, sd)
    else:
        pair_resume(cfg, sd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
