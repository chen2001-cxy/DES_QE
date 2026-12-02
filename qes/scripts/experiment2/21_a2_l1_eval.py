"""A2-2 L1 evaluation: frozen selection, evaluation split, day-block bootstrap."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.a2_structure import (  # noqa: E402
    MLPHead, PQCHead, StructureEncoder, load_structure_data,
)
from qe.quantum.experiment import per_context_regret  # noqa: E402
from qe.quantum.reporting import paired_day_block_bootstrap  # noqa: E402
from qe.quantum.train import build_model, predict_scores  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_head(path: Path, kind: str):
    payload = torch.load(path, weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if kind == "EMLP":
        model = MLPHead().double()
    elif kind == "E-PQC-0":
        model = PQCHead(ring=False, init_scale=0.02).double()
    elif kind == "E-PQC-C":
        model = PQCHead(ring=True, init_scale=0.02).double()
    else:
        raise ValueError(kind)
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    return model


def encoder_eval_repr(sd, enc, eval_idx):
    z = []
    with torch.no_grad():
        for j in range(0, len(eval_idx), 8):
            idx = eval_idx[j:j + 8]
            x = torch.tensor(sd.x_pool[idx], dtype=torch.float64)
            m = torch.tensor(sd.masks[idx], dtype=torch.bool)
            ni = torch.tensor(sd.node_index[idx], dtype=torch.long)
            a = torch.tensor(sd.a_pool[sd.pool_index[idx]], dtype=torch.float64)
            d = torch.tensor(sd.d_pool[sd.pool_index[idx]], dtype=torch.float64)
            c = torch.tensor(sd.ctx[idx], dtype=torch.float64)
            out, _ = enc(x, m, ni, a, d, c)
            z.append(out.numpy())
    return np.concatenate(z, axis=0)


def head_predict(model, z, mean, std):
    b, s, dim = z.shape
    xs = (z - mean.reshape(1, 1, dim)) / std.reshape(1, 1, dim)
    x = torch.tensor(xs.reshape(b * s, 1, dim), dtype=torch.float64)
    empty = (np.zeros((1, 1, dim)) - mean.reshape(1, 1, dim)) / std.reshape(1, 1, dim)
    e = torch.tensor(np.repeat(empty, b * s, axis=0), dtype=torch.float64)
    with torch.no_grad():
        pred = model(x, e).squeeze(1).numpy().reshape(b, s)
    return pred


def mean_regret(pred, labels, data):
    rs = [per_context_regret(pred, labels, data.domains[k]["full"]) for k in (1, 2, 3)]
    return np.mean(rs, axis=0)


def main() -> int:
    run_root = ROOT / "runs/experiment2/a2/full_58a16e872d554b84"
    manifest_path = run_root / "selection_manifest.json"
    out = ROOT / "reports/experiment2/a2/l1_eval"
    if out.exists():
        raise SystemExit(f"evaluation output exists; refusing overwrite: {out}")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if man["C_star"] != "M6":
        raise SystemExit(f"unexpected frozen C*: {man['C_star']}")
    cfg = json.loads((ROOT / "configs/experiment2/a2_formal.yaml").read_text(encoding="utf-8")) if False else None
    sd = load_structure_data(ROOT / "reports/09_set_cache_full_088cac8d.npz",
                             ROOT / "data_processed/metr_la_v2/adj_sym_noloop.npy")
    data = sd.data
    ev = np.flatnonzero(data.split.eval)
    days = np.rint(data.ctx[ev, 0] * 11).astype(int)
    labels = data.labels[ev]
    seeds = (0, 1, 2)
    lr = float(man["selected_encoder_lr"])
    preds = {"M6": {}, "EMLP": {}, "E-PQC-0": {}, "E-PQC-C": {}}
    # frozen M6
    m6 = man["M6"]
    for s in seeds:
        key = f"seed{s}"
        ck = ROOT / m6["checkpoint_paths"][key]
        if sha(ck) != m6["checkpoint_sha256"][key]:
            raise SystemExit(f"M6 checkpoint mismatch seed {s}")
        model = build_model("M6", hidden=64).double()
        model.load_state_dict(torch.load(ck, weights_only=False))
        model.eval()
        preds["M6"][s] = predict_scores("M6", model, data, ev, np.arange(176)) * data.label_scale
    # A2 models
    for s in seeds:
        enc_ck = run_root / "encoders" / f"a2_enc_lr{lr:g}_s{s}" / "best.pt"
        if sha(enc_ck) != man["encoder_checkpoints"][str(s)]:
            raise SystemExit(f"encoder checkpoint mismatch seed {s}")
        enc = StructureEncoder().double()
        enc.load_state_dict(torch.load(enc_ck, weights_only=False)["encoder"])
        enc.eval().requires_grad_(False)
        rep_path = run_root / f"repr_seed{s}.npz"
        if sha(rep_path) != man["representation_files"][str(s)]:
            raise SystemExit(f"representation mismatch seed {s}")
        rep = np.load(rep_path)
        z = encoder_eval_repr(sd, enc, ev)
        X = head_predict(load_head(run_root / "heads" / f"a2_emlp_lr0.001_s{s}" / "best.pt", "EMLP"),
                         z, rep["mean"], rep["std"])
        preds["EMLP"][s] = X * data.label_scale
        for arm, key in (("E-PQC-0", "E-PQC-0"), ("E-PQC-C", "E-PQC-C")):
            path = run_root / "heads" / f"a2_{arm.lower().replace('-', '')}_c5_s{s}" / "best.pt"
            X = head_predict(load_head(path, key), z, rep["mean"], rep["std"])
            preds[key][s] = X * data.label_scale
    # metrics
    reg = {m: {s: mean_regret(p, labels, data) for s, p in preds[m].items()} for m in preds}
    model_summary = {}
    for m in preds:
        vals = [float(reg[m][s].mean()) for s in seeds]
        model_summary[m] = {"mean_regret": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)),
                            "per_seed": {str(s): vals[i] for i, s in enumerate(seeds)},
                            "mae_full": float(np.mean([np.mean(np.abs(preds[m][s] - labels)) for s in seeds]))}
    # paired differences over seed-mean per-context regret
    pairs = {}
    for name, a, b in (("E-PQC-C_vs_Cstar", "E-PQC-C", "M6"),
                       ("E-PQC-C_vs_EMLP", "E-PQC-C", "EMLP"),
                       ("E-PQC-C_vs_M6", "E-PQC-C", "M6"),
                       ("E-PQC-0_vs_E-PQC-C", "E-PQC-0", "E-PQC-C")):
        ra = np.mean([reg[a][s] for s in seeds], axis=0)
        rb = np.mean([reg[b][s] for s in seeds], axis=0)
        diff = rb - ra  # positive: a lower regret than b
        per_seed = {str(s): float(reg[b][s].mean() - reg[a][s].mean()) for s in seeds}
        pairs[name] = {"reference": b, "delta_R": float(diff.mean()),
                       "per_seed_delta_R": per_seed,
                       "positive_seeds": int(sum(v > 0 for v in per_seed.values())),
                       "bootstrap": paired_day_block_bootstrap(diff, days, reps=10000)}
    rstar = model_summary["M6"]["mean_regret"]
    main = pairs["E-PQC-C_vs_Cstar"]
    if rstar >= 0.005:
        gate = {"branch": "A", "absolute_ok": main["delta_R"] >= 0.005,
                "relative_ok": main["delta_R"] / rstar >= 0.05,
                "interval_ok": main["bootstrap"]["lo"] > 0,
                "seed_ok": main["positive_seeds"] >= 2}
        gate["passed"] = all(gate[k] for k in ("absolute_ok", "relative_ok", "interval_ok", "seed_ok"))
    else:
        gate = {"branch": "B_low_regret_ceiling", "absolute_ok": False,
                "relative_ok": False, "interval_ok": main["bootstrap"]["lo"] > 0,
                "seed_ok": main["positive_seeds"] >= 2, "passed": False}
    out.mkdir(parents=True)
    np.savez_compressed(out / "predictions.npz", **{f"{m}_{s}": preds[m][s] for m in preds for s in seeds},
                        contexts=ev, days=days)
    summary = {"status": "l1_eval_completed", "selection_manifest": str(manifest_path),
               "selection_manifest_sha256": sha(manifest_path), "C_star": man["C_star"],
               "evaluation_contexts": len(ev), "days": sorted(set(days.tolist())),
               "label_scale": float(data.label_scale), "models": model_summary, "paired": pairs,
               "gate": gate, "evaluation_closed_before_open": True}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
