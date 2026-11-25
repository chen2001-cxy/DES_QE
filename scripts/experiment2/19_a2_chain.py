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


def regret_metrics(pred, labels, data):
    regs = [per_context_regret(pred, labels, data.domains[k]["seen"]) for k in (1, 2, 3)]
    return {"regret": float(np.mean(regs)), "mae": float(np.mean(np.abs(pred - labels)))}


def save_ckpt(path: Path, payload):
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_json(path: Path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def train_encoder_segment(sd, cfg, lr, seed, epochs, outdir, resume=False):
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
        best = torch.load(outdir / "best.pt", weights_only=False)["best"] if (outdir / "best.pt").exists() else None
    seen = sd.data.seen
    train = np.flatnonzero(sd.data.split.train)
    val = np.flatnonzero(sd.data.split.val)
    allmask = np.ones_like(seen)
    t0 = time.perf_counter()
    for epoch in range(start, start + epochs):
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
        if best is None or met["regret"] < best["regret"]:
            best = {"epoch": epoch, **met}
            save_ckpt(outdir / "best.pt", {"encoder": enc.state_dict(), "aux": aux.state_dict(),
                                           "opt": opt.state_dict(), "epoch": epoch,
                                           "history": history, "best": best})
        save_ckpt(ckpt, {"encoder": enc.state_dict(), "aux": aux.state_dict(),
                         "opt": opt.state_dict(), "epoch": epoch,
                         "history": history, "best": best})
    save_json(outdir / "metrics.json", {"completed_epochs": start + epochs,
                                        "history": history, "best": best,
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
                       seed, epochs, outdir, resume=False, lr=1e-3):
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
        best = torch.load(outdir / "best.pt", weights_only=False)["best"] if (outdir / "best.pt").exists() else None
    n = x_train.shape[0] * x_train.shape[1]
    xf = x_train.reshape(n, 6).numpy(); yf = y_train.reshape(-1).numpy()
    ef = empty[0].reshape(1, 6).repeat(n, 1)
    tv = x_val.shape[0] * x_val.shape[1]
    xvf = x_val.reshape(tv, 6); yvf = y_val.reshape(tv)
    ev = empty[0].reshape(1, 6).repeat(tv, 1)
    t0 = time.perf_counter()
    for epoch in range(start, start + epochs):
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
        if best is None or met["regret"] < best["regret"]:
            best = {"epoch": epoch, **met}
            save_ckpt(outdir / "best.pt", {"model": model.state_dict(), "opt": opt.state_dict(),
                                           "epoch": epoch, "history": history, "best": best})
        save_ckpt(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(),
                         "epoch": epoch, "history": history, "best": best})
    save_json(outdir / "metrics.json", {"completed_epochs": start + epochs,
                                        "history": history, "best": best,
                                        "seconds": time.perf_counter() - t0})
    return model, history, best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/a2_formal.yaml")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if cfg["data"]["evaluation_closed"] is not True:
        raise SystemExit("evaluation must stay closed")
    torch.set_num_threads(int(cfg["runtime"]["torch_num_threads"]))
    torch.use_deterministic_algorithms(True)
    sd = load_structure_data(ROOT / cfg["data"]["cache"], ROOT / cfg["data"]["graph"])
    if not args.pilot:
        raise SystemExit("only --pilot is enabled in the resumable chain pilot")
    out = ROOT / "reports/experiment2/a2/chain_pilot"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    seen = sd.data.seen
    train = np.flatnonzero(sd.data.split.train)
    val = np.flatnonzero(sd.data.split.val)
    enc = train_encoder_segment(sd, cfg, 5e-4, 0, 2, out / "encoder", resume=False)
    enc2 = train_encoder_segment(sd, cfg, 5e-4, 0, 1, out / "encoder", resume=True)
    ztr, z0tr, ytr = encode(sd, enc2["encoder"], train, seen)
    zva, z0va, yva = encode(sd, enc2["encoder"], val, np.ones_like(seen))
    nonempty = torch.tensor(sd.masks[train][:, seen].sum(axis=2) > 0)
    scaler = fit_latent_standardizer(ztr.numpy(), nonempty.numpy())
    ztr_s = torch.tensor(scaler.transform(ztr.numpy()), dtype=torch.float64)
    zva_s = torch.tensor(scaler.transform(zva.numpy()), dtype=torch.float64)
    empty = torch.tensor(scaler.empty(1), dtype=torch.float64)
    pair = {}
    for arm, ring in (("E-PQC-C", True), ("E-PQC-0", False)):
        pair[arm] = PQCHead(ring=ring, init_scale=0.005).double()
    pair["E-PQC-0"].load_state_dict(pair["E-PQC-C"].state_dict())
    def state_hash(model):
        state = model.state_dict()
        return hashlib.sha256(state["model.weights"].detach().numpy().tobytes()
                              + state["model.w_q"].detach().numpy().tobytes()).hexdigest()
    init_hashes = {k: state_hash(v) for k, v in pair.items()}
    for arm, model in pair.items():
        train_head_segment(sd, cfg, model, ztr_s, ytr, empty, zva_s, yva,
                           0, 2, out / arm, resume=False)
        train_head_segment(sd, cfg, model, ztr_s, ytr, empty, zva_s, yva,
                           0, 1, out / arm, resume=True)
    report = {
        "status": "resumable_chain_pilot_no_eval",
        "encoder": {"best": enc2["best"], "completed_epochs": 3,
                    "checkpoint": str(out / "encoder/best.pt"),
                    "checkpoint_sha256": sha(out / "encoder/best.pt")},
        "representation": {"shape": list(ztr_s.shape), "hash": array_sha256(ztr_s.numpy())},
        "pair": {"initial_parameter_hashes": init_hashes,
                 "checkpoints": {k: sha(out / k / "best.pt") for k in pair}},
        "eval_used": False,
    }
    save_json(out / "pilot.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
