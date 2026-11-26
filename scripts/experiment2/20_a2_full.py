"""A2-2 full 48-run executor with resumable selection. Not for evaluation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


chain = _load("scripts/experiment2/19_a2_chain.py", "a2_chain")
planmod = _load("scripts/experiment2/18_a2_train.py", "a2_plan")
from qe.quantum.a2_structure import (  # noqa: E402
    MLPHead, PQCHead, array_sha256, fit_latent_standardizer,
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_identity() -> dict:
    return {f: sha(ROOT / f) for f in (
        "scripts/experiment2/19_a2_chain.py",
        "scripts/experiment2/20_a2_full.py",
        "src/qe/quantum/a2_structure.py",
    )}


def run_id(cfg: dict) -> str:
    raw = json.dumps({"cfg": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                      "cache": sha(ROOT / cfg["data"]["cache"]),
                      "graph": sha(ROOT / cfg["data"]["graph"]),
                      "code": code_identity()}, sort_keys=True).encode()
    return "full_" + hashlib.sha256(raw).hexdigest()[:16]


def load_rep(root: Path, seed: int):
    d = np.load(root / f"repr_seed{seed}.npz")
    return (torch.tensor(d["train"], dtype=torch.float64),
            torch.tensor(d["y_train"], dtype=torch.float64),
            torch.tensor(d["val"], dtype=torch.float64),
            torch.tensor(d["y_val"], dtype=torch.float64),
            torch.tensor(d["empty"], dtype=torch.float64), d)


def build_reps(sd, cfg, root, selected_lr, seeds):
    for seed in seeds:
        ckdir = root / "encoders" / f"a2_enc_lr{selected_lr:g}_s{seed}"
        enc, _ = chain.load_encoder_best(ckdir)
        seen = sd.data.seen
        train = np.flatnonzero(sd.data.split.train)
        val = np.flatnonzero(sd.data.split.val)
        ztr, _, ytr = chain.encode(sd, enc, train, seen)
        zva, _, yva = chain.encode(sd, enc, val, np.ones_like(seen))
        nonempty = torch.tensor(sd.masks[train][:, seen].sum(axis=2) > 0)
        scaler = fit_latent_standardizer(ztr.numpy(), nonempty.numpy())
        np.savez_compressed(root / f"repr_seed{seed}.npz",
                            train=scaler.transform(ztr.numpy()), y_train=ytr.numpy(),
                            val=scaler.transform(zva.numpy()), y_val=yva.numpy(),
                            empty=scaler.empty(1), mean=scaler.mean, std=scaler.std,
                            encoder_sha256=sha(ckdir / "best.pt"),
                            repr_sha256=array_sha256(scaler.transform(ztr.numpy())))


def execute(cfg, sd, root: Path, resume: bool, max_epochs: int):
    if root.exists() and not resume:
        raise SystemExit(f"refusing existing output without --resume: {root}")
    root.mkdir(parents=True, exist_ok=True)
    runs = planmod.build_plan(cfg)
    seeds = [int(s) for s in cfg["seeds"]]
    lrs = [float(x) for x in cfg["encoder"]["learning_rate_candidates"]]
    # 1) encoder candidates
    enc_results = {}
    for lr in lrs:
        for seed in seeds:
            spec = next(r for r in runs if r["kind"] == "encoder" and r["learning_rate"] == lr and r["seed"] == seed)
            outdir = root / "encoders" / spec["run_id"]
            identity = chain.identity_of(cfg, "encoder", seed, lr)
            res = chain.train_encoder_segment(sd, cfg, lr, seed, max_epochs, outdir,
                                              resume=resume, identity=identity, target_epochs=max_epochs)
            enc_results[(lr, seed)] = res
    # shared LR by mean best regret across seeds
    lr_scores = {}
    for lr in lrs:
        vals = [enc_results[(lr, s)]["best"]["regret"] for s in seeds]
        lr_scores[lr] = float(np.mean(vals))
    selected_lr = min(lr_scores, key=lr_scores.get)
    build_reps(sd, cfg, root, selected_lr, seeds)
    # 2) E-MLP
    emlp_results = {}
    for lr in [float(x) for x in cfg["heads"]["E-MLP"]["learning_rate_candidates"]]:
        for seed in seeds:
            ztr, ytr, zva, yva, empty, _ = load_rep(root, seed)
            model = MLPHead().double()
            outdir = root / "heads" / f"a2_emlp_lr{lr:g}_s{seed}"
            chain.train_head_segment(sd, cfg, model, ztr, ytr, empty, zva, yva, seed,
                                     max_epochs, outdir, resume=resume, lr=lr,
                                     identity=chain.identity_of(cfg, "E-MLP", seed, lr),
                                     target_epochs=max_epochs)
            emlp_results[(lr, seed)] = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))["best"]
    emlp_scores = {lr: float(np.mean([emlp_results[(lr, s)]["regret"] for s in seeds]))
                   for lr in [float(x) for x in cfg["heads"]["E-MLP"]["learning_rate_candidates"]]}
    selected_emlp = min(emlp_scores, key=emlp_scores.get)
    # 3) paired PQC
    pqc = {}
    cands = cfg["heads"]["pqc_pair"]["candidates"]
    for ci, cand in enumerate(cands):
        for seed in seeds:
            ztr, ytr, zva, yva, empty, _ = load_rep(root, seed)
            c_head = PQCHead(ring=True, init_scale=float(cand["init_scale"])).double()
            z_head = PQCHead(ring=False, init_scale=float(cand["init_scale"])).double()
            z_head.load_state_dict(c_head.state_dict())
            for arm, model in (("E-PQC-C", c_head), ("E-PQC-0", z_head)):
                outdir = root / "heads" / f"a2_{arm.lower().replace('-', '')}_c{ci}_s{seed}"
                chain.train_head_segment(sd, cfg, model, ztr, ytr, empty, zva, yva, seed,
                                         max_epochs, outdir, resume=resume, lr=float(cand["learning_rate"]),
                                         identity=chain.identity_of(cfg, arm, seed, cand["learning_rate"],
                                                                    cand["init_scale"], {"candidate": ci}),
                                         target_epochs=max_epochs)
                pqc[(ci, seed, arm)] = json.loads((outdir / "metrics.json").read_text(encoding="utf-8"))["best"]
    pqc_scores = {ci: float(np.mean([pqc[(ci, s, "E-PQC-C")]["regret"] for s in seeds]))
                  for ci in range(len(cands))}
    selected_ci = min(pqc_scores, key=pqc_scores.get)
    # manifest
    manifest = {
        "status": "full_48_run_completed_no_eval",
        "selected_encoder_lr": selected_lr,
        "encoder_checkpoints": {str(s): sha(root / "encoders" / f"a2_enc_lr{selected_lr:g}_s{s}/best.pt")
                                 for s in seeds},
        "representation_files": {str(s): sha(root / f"repr_seed{s}.npz") for s in seeds},
        "selected_E_MLP_lr": selected_emlp,
        "selected_PQC_candidate": int(selected_ci),
        "PQC_candidate": cands[selected_ci],
        "paired_runs": {str(s): {"E-PQC-0": f"a2_epqc0_c{selected_ci}_s{s}",
                                  "E-PQC-C": f"a2_epqcc_c{selected_ci}_s{s}"} for s in seeds},
        "M6": cfg["classic_reference"]["M6"],
        "cache_sha256": sha(ROOT / cfg["data"]["cache"]),
        "graph_sha256": sha(ROOT / cfg["data"]["graph"]),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "code_identity": code_identity(),
        "evaluation_closed": True,
    }
    chain.save_json(root / "selection_manifest.json", manifest)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/a2_formal.yaml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if cfg["data"]["evaluation_closed"] is not True:
        raise SystemExit("evaluation must stay closed")
    torch.set_num_threads(int(cfg["runtime"]["torch_num_threads"]))
    torch.use_deterministic_algorithms(True)
    sd = chain.load_structure_data(ROOT / cfg["data"]["cache"], ROOT / cfg["data"]["graph"])
    root = ROOT / "runs/experiment2/a2" / run_id(cfg)
    max_epochs = int(args.max_epochs or cfg["encoder"]["max_epochs"])
    manifest = execute(cfg, sd, root, args.resume, max_epochs)
    print(json.dumps({"root": str(root), "manifest": manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
