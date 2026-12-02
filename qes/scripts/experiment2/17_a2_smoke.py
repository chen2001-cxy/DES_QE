"""A2-1 smoke: structure encoder + three shared-representation heads (seed 0 only)."""

from __future__ import annotations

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


def peak_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        s = PMC(); s.cb = ctypes.sizeof(PMC)
        k = ctypes.WinDLL("kernel32"); p = ctypes.WinDLL("psapi")
        k.GetCurrentProcess.restype = wintypes.HANDLE
        p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(s), s.cb)
        return float(s.PeakWorkingSetSize / (1024 * 1024))
    except Exception:
        return 0.0


def make_batch(sd, contexts, seen):
    x = torch.tensor(sd.x_pool[contexts], dtype=torch.float64)
    mask = torch.tensor(sd.masks[contexts][:, seen], dtype=torch.bool)
    node_index = torch.tensor(sd.node_index[contexts], dtype=torch.long)
    a = torch.tensor(sd.a_pool[sd.pool_index[contexts]], dtype=torch.float64)
    d = torch.tensor(sd.d_pool[sd.pool_index[contexts]], dtype=torch.float64)
    ctx = torch.tensor(sd.ctx[contexts], dtype=torch.float64)
    y = torch.tensor(sd.labels[contexts][:, seen], dtype=torch.float64)
    return x, mask, node_index, a, d, ctx, y


def model_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def grad_norm(params):
    vals = [float(p.grad.detach().norm()) for p in params if p.grad is not None]
    return float(np.sqrt(np.sum(np.square(vals)))) if vals else 0.0


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs/experiment2/a2_smoke.yaml").read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    sd = load_structure_data(ROOT / cfg["cache"], ROOT / cfg["graph"])
    seen = sd.data.seen
    train = np.flatnonzero(sd.data.split.train)
    val = np.flatnonzero(sd.data.split.val)
    torch.manual_seed(0); np.random.seed(0)
    encoder = StructureEncoder().double()
    aux = MLPHead().double()
    opt = torch.optim.Adam(list(encoder.parameters()) + list(aux.parameters()), lr=1e-3)
    t0 = time.perf_counter()
    grad_encoder = []
    for epoch in range(int(cfg["epochs"])):
        order = np.random.permutation(train)
        losses = []
        for j in range(0, len(order), int(cfg["context_batch"])):
            idx = order[j:j + int(cfg["context_batch"])]
            x, mask, ni, a, d, c, y = make_batch(sd, idx, seen)
            z, _ = encoder(x, mask, ni, a, d, c)
            z0, _ = encoder(x, torch.zeros_like(mask), ni, a, d, c)
            pred = aux(z, z0[:, :1, :])
            loss = torch.mean((pred - y) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.detach()))
            grad_encoder.append(grad_norm(list(encoder.parameters())))
    encoder_seconds = time.perf_counter() - t0
    encoder_grad_range = [float(min(grad_encoder)), float(max(grad_encoder))]
    encoder.requires_grad_(False)
    encoder.zero_grad(set_to_none=True)
    encoder.eval()

    def representations(contexts):
        xs, masks, nis, aa, dd, cc, yy = [], [], [], [], [], [], []
        for j in range(0, len(contexts), int(cfg["context_batch"])):
            idx = contexts[j:j + int(cfg["context_batch"])]
            x, mask, ni, a, d, c, y = make_batch(sd, idx, seen)
            with torch.no_grad():
                z, parts = encoder(x, mask, ni, a, d, c)
                z0, _ = encoder(x, torch.zeros_like(mask), ni, a, d, c)
            xs.append(z); masks.append(parts); nis.append(z0)
            yy.append(y)
        return torch.cat(xs), torch.cat(nis), torch.cat(yy)

    train_z, train_z0, train_y = representations(train)
    val_z, val_z0, val_y = representations(val)
    train_nonempty = torch.tensor(sd.masks[train][:, seen].sum(axis=2) > 0)
    scaler = fit_latent_standardizer(train_z.numpy(), train_nonempty.numpy())
    train_std = scaler.transform(train_z.numpy())
    val_std = scaler.transform(val_z.numpy())
    empty_std = scaler.empty(len(train))
    empty_val_std = scaler.empty(len(val))

    heads = {"E-MLP": MLPHead().double(), "E-PQC-0": PQCHead(ring=False).double(),
             "E-PQC-C": PQCHead(ring=True).double()}
    results = {}
    for name, head in heads.items():
        # Keep encoder frozen and verify no gradient reaches it.
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        hgrads, losses, epoch_losses = [], [], []
        t1 = time.perf_counter()
        n = train_std.shape[0] * train_std.shape[1]
        xf = train_std.reshape(n, train_std.shape[-1]).astype(np.float64)
        yf = train_y.reshape(-1).numpy().astype(np.float64)
        ef = empty_std[0].reshape(1, 6).repeat(n, 0)
        for epoch in range(int(cfg["epochs"])):
            head.train()
            perm = torch.randperm(n)
            for j in range(0, n, int(cfg["head_batch"])):
                ids = perm[j:j + int(cfg["head_batch"])]
                xb = torch.tensor(xf[ids], dtype=torch.float64)
                eb = torch.tensor(ef[ids], dtype=torch.float64)
                yb = torch.tensor(yf[ids], dtype=torch.float64)
                pred = head(xb.unsqueeze(1), eb.unsqueeze(1)).squeeze(1)
                assert pred.shape == yb.shape, (pred.shape, yb.shape)
                loss = torch.mean((pred - yb) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(float(loss.detach())); hgrads.append(grad_norm(list(head.parameters())))
            epoch_losses.append(float(np.mean(losses[-((n + int(cfg["head_batch"]) - 1) // int(cfg["head_batch"])):])))
        results[name] = {
            "parameters": model_params(head),
            "epoch_seconds": time.perf_counter() - t1,
            "first_batch_loss": losses[0],
            "last_batch_loss": losses[-1],
            "first_epoch_mean_loss": epoch_losses[0],
            "last_epoch_mean_loss": epoch_losses[-1],
            "head_grad_norm_min_max": [float(min(hgrads)), float(max(hgrads))],
            "encoder_grads_after_backward": [p.grad is not None for p in encoder.parameters()],
            "repr_hash": array_sha256(train_std),
        }
    out = {
        "status": "smoke_only_no_eval", "seed": 0,
        "encoder_parameters": model_params(encoder), "encoder_seconds": encoder_seconds,
        "encoder_grad_norm_min_max": encoder_grad_range,
        "encoder_epochs": int(cfg["epochs"]), "head_epochs": int(cfg["epochs"]),
        "torch_threads": 1,
        "train_contexts": len(train), "val_contexts": len(val), "train_sets_per_context": int(seen.sum()),
        "standardizer_nonempty_train_sets": int(train_nonempty.sum()),
        "representation_shape": list(train_std.shape), "representation_hash": array_sha256(train_std),
        "val_representation_shape": list(val_std.shape),
        "heads": results, "peak_memory_mb_cumulative": peak_mb(),
        "eval_used": False,
    }
    outdir = ROOT / cfg["output_dir"] / "smoke_seed0"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "smoke.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
