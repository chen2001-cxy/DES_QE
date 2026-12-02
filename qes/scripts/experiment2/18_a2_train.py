"""A2-2 plan/dry-run and resource precheck. Does not run the full 48-run grid."""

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


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def validate_m6(cfg: dict) -> dict:
    m = json.loads((ROOT / cfg["classic_reference"]["M6"]["source_manifest"]).read_text(encoding="utf-8"))
    ref = cfg["classic_reference"]["M6"]
    actual_manifest = sha(ROOT / ref["source_manifest"])
    if actual_manifest != ref["source_manifest_sha256"]:
        raise SystemExit("M6 source manifest sha mismatch")
    if m["selected"]["M6"]["candidate_hash"] != ref["candidate_hash"]:
        raise SystemExit("M6 candidate hash mismatch")
    for seed, run_id in ref["run_ids"].items():
        ck = ROOT / ref["checkpoint_paths"][seed]
        if sha(ck) != ref["checkpoint_sha256"][seed]:
            raise SystemExit(f"M6 checkpoint sha mismatch: {seed}")
        manifest_run = m["selected"]["M6"]["runs"][seed[-1]]
        if manifest_run["run_id"] != run_id:
            raise SystemExit(f"M6 run_id mismatch: {seed}")
        if manifest_run.get("checkpoint_sha256") != ref["checkpoint_sha256"][seed]:
            raise SystemExit(f"M6 manifest checkpoint sha mismatch: {seed}")
    return {"manifest_sha256": actual_manifest, "candidate_hash": ref["candidate_hash"],
            "checkpoints": ref["checkpoint_sha256"]}


def build_plan(cfg: dict) -> list[dict]:
    """Exactly 6 encoders + 6 E-MLP + 36 paired PQC runs = 48."""
    runs = []
    for lr in cfg["encoder"]["learning_rate_candidates"]:
        for seed in cfg["seeds"]:
            runs.append({"run_id": f"a2_enc_lr{lr:g}_s{seed}", "kind": "encoder",
                         "learning_rate": float(lr), "seed": int(seed)})
    for lr in cfg["heads"]["E-MLP"]["learning_rate_candidates"]:
        for seed in cfg["seeds"]:
            runs.append({"run_id": f"a2_emlp_lr{lr:g}_s{seed}", "kind": "E-MLP",
                         "learning_rate": float(lr), "seed": int(seed)})
    for ci, cand in enumerate(cfg["heads"]["pqc_pair"]["candidates"]):
        for seed in cfg["seeds"]:
            for arm in cfg["heads"]["pqc_pair"]["arms"]:
                runs.append({"run_id": f"a2_{arm.lower().replace('-', '')}_c{ci}_s{seed}",
                             "kind": arm, "candidate": ci,
                             "learning_rate": float(cand["learning_rate"]),
                             "init_scale": float(cand["init_scale"]), "seed": int(seed)})
    ids = [r["run_id"] for r in runs]
    if len(ids) != 48:
        raise SystemExit(f"expected 48 runs, got {len(ids)}")
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate A2-2 run ids")
    expected_kinds = {"encoder": 6, "E-MLP": 6, "E-PQC-0": 18, "E-PQC-C": 18}
    actual = {k: sum(r["kind"] == k for r in runs) for k in expected_kinds}
    if actual != expected_kinds:
        raise SystemExit(f"kind count mismatch: {actual}")
    return runs


def make_batch(sd, contexts, seen_mask):
    return (torch.tensor(sd.x_pool[contexts], dtype=torch.float64),
            torch.tensor(sd.masks[contexts][:, seen_mask], dtype=torch.bool),
            torch.tensor(sd.node_index[contexts], dtype=torch.long),
            torch.tensor(sd.a_pool[sd.pool_index[contexts]], dtype=torch.float64),
            torch.tensor(sd.d_pool[sd.pool_index[contexts]], dtype=torch.float64),
            torch.tensor(sd.ctx[contexts], dtype=torch.float64),
            torch.tensor(sd.labels[contexts][:, seen_mask], dtype=torch.float64))


def batch_order_hash(n: int, batch: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    hasher = hashlib.sha256()
    for i in range(0, n, batch):
        hasher.update(np.asarray(order[i:i + batch], dtype=np.int64).tobytes())
    return hasher.hexdigest()


def train_encoder(sd, cfg, lr: float, seed: int, epochs: int) -> dict:
    torch.manual_seed(seed); np.random.seed(seed)
    enc = StructureEncoder().double()
    aux = MLPHead().double()
    opt = torch.optim.Adam(list(enc.parameters()) + list(aux.parameters()), lr=lr,
                           betas=tuple(cfg["optimizer"]["betas"]), eps=float(cfg["optimizer"]["eps"]),
                           amsgrad=bool(cfg["optimizer"]["amsgrad"]),
                           weight_decay=float(cfg["optimizer"]["weight_decay"]))
    seen = sd.data.seen
    train = np.flatnonzero(sd.data.split.train)
    t0 = time.perf_counter()
    for _ in range(epochs):
        order = np.random.permutation(train)
        for j in range(0, len(order), int(cfg["encoder"]["batch_contexts"])):
            idx = order[j:j + int(cfg["encoder"]["batch_contexts"])]
            x, m, ni, a, d, c, y = make_batch(sd, idx, seen)
            z, _ = enc(x, m, ni, a, d, c)
            z0, _ = enc(x, torch.zeros_like(m), ni, a, d, c)
            loss = torch.mean((aux(z, z0[:, :1, :]) - y) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
    return {"model": enc, "seconds": time.perf_counter() - t0,
            "params": sum(p.numel() for p in enc.parameters())}


def enforce_runtime(cfg: dict) -> dict:
    if cfg["data"].get("evaluation_closed") is not True:
        raise SystemExit("evaluation_closed must be true for A2-2")
    torch.set_num_threads(int(cfg["runtime"]["torch_num_threads"]))
    if bool(cfg["runtime"].get("deterministic_algorithms")):
        torch.use_deterministic_algorithms(True)
    return {"evaluation_closed": True,
            "torch_num_threads": int(cfg["runtime"]["torch_num_threads"]),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled())}


def precheck(cfg: dict, out_path: Path) -> dict:
    runtime = enforce_runtime(cfg)
    sd = load_structure_data(ROOT / cfg["data"]["cache"], ROOT / cfg["data"]["graph"])
    m6 = validate_m6(cfg)
    runs = build_plan(cfg)
    seen = sd.data.seen
    train = np.flatnonzero(sd.data.split.train)
    val = np.flatnonzero(sd.data.split.val)

    enc = train_encoder(sd, cfg, 5e-4, 0, 3)
    encoder = enc["model"].eval().requires_grad_(False)

    def representations(contexts):
        xx, mm, nn, aa, dd, cc, yy = [], [], [], [], [], [], []
        for j in range(0, len(contexts), 8):
            idx = contexts[j:j + 8]
            x, m, ni, a, d, c, y = make_batch(sd, idx, seen)
            with torch.no_grad():
                z, _ = encoder(x, m, ni, a, d, c)
                z0, _ = encoder(x, torch.zeros_like(m), ni, a, d, c)
            xx.append(z); mm.append(z0); nn.append(y)
        return torch.cat(xx), torch.cat(mm), torch.cat(nn)

    train_z, train_z0, train_y = representations(train)
    nonempty = torch.tensor(sd.masks[train][:, seen].sum(axis=2) > 0)
    scaler = fit_latent_standardizer(train_z.numpy(), nonempty.numpy())
    train_std = scaler.transform(train_z.numpy())
    z0_std = scaler.empty(len(train))

    pair_cand = cfg["heads"]["pqc_pair"]["candidates"][0]
    pair = {}
    for arm, ring in (("E-PQC-C", True), ("E-PQC-0", False)):
        head = PQCHead(ring=ring, init_scale=float(pair_cand["init_scale"])).double()
        if arm == "E-PQC-0":
            # Initialize from the exact E-PQC-C parameters, not a fresh RNG.
            head.load_state_dict(pair["E-PQC-C"]["head"].state_dict())
        pair[arm] = {"head": head}
    def pqc_state_hash(head):
        state = head.state_dict()
        return hashlib.sha256(
            state["model.weights"].detach().numpy().tobytes()
            + state["model.w_q"].detach().numpy().tobytes()
        ).hexdigest()
    init_hashes = {k: pqc_state_hash(v["head"]) for k, v in pair.items()}
    # Same data order for both arms.
    n = train_std.shape[0] * train_std.shape[1]
    xf = train_std.reshape(n, 6); yf = train_y.reshape(-1).numpy()
    empty = z0_std[0].reshape(1, 6)
    order = np.random.default_rng(0).permutation(n)
    order_hash = hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()
    pair_results = {}
    for arm, ring in (("E-PQC-C", True), ("E-PQC-0", False)):
        head = pair[arm]["head"]
        opt = torch.optim.Adam(head.parameters(), lr=float(pair_cand["learning_rate"]),
                               betas=tuple(cfg["optimizer"]["betas"]), eps=float(cfg["optimizer"]["eps"]),
                               amsgrad=bool(cfg["optimizer"]["amsgrad"]))
        t1 = time.perf_counter()
        for _ in range(3):
            for j in range(0, n, int(cfg["heads"]["batch_sets"])):
                ids = order[j:j + int(cfg["heads"]["batch_sets"])]
                xb = torch.tensor(xf[ids], dtype=torch.float64).unsqueeze(1)
                eb = torch.tensor(np.repeat(empty, len(ids), axis=0), dtype=torch.float64).unsqueeze(1)
                yb = torch.tensor(yf[ids], dtype=torch.float64)
                pred = head(xb, eb).squeeze(1)
                assert pred.shape == yb.shape
                loss = torch.mean((pred - yb) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
        pair_results[arm] = {"seconds": time.perf_counter() - t1, "params": sum(p.numel() for p in head.parameters())}

    out = {
        "status": "precheck_only_no_full_grid_no_eval",
        "m6": m6, "plan_count": len(runs),
        "plan_counts": {k: sum(r["kind"] == k for r in runs) for k in ("encoder", "E-MLP", "E-PQC-0", "E-PQC-C")},
        "encoder": {"params": enc["params"], "seconds_3ep": enc["seconds"]},
        "representation_shape": list(train_std.shape),
        "representation_hash": array_sha256(train_std),
        "standardizer_nonempty": int(nonempty.sum()),
        "pair": {"candidate": pair_cand, "initial_parameter_hashes": init_hashes,
                 "order_hash": order_hash, "arms": pair_results},
        "runtime": runtime,
        "peak_memory_mb_cumulative": peak_mb(),
        "eval_used": False,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/a2_formal.yaml")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--precheck", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    runtime = enforce_runtime(cfg)
    m6 = validate_m6(cfg)
    runs = build_plan(cfg)
    if args.plan or not args.precheck:
        print(json.dumps({"mode": "plan", "runtime": runtime, "m6": m6, "count": len(runs), "runs": runs},
                         ensure_ascii=False, indent=2))
        return 0
    out = precheck(cfg, ROOT / "reports/experiment2/a2/precheck.json")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
