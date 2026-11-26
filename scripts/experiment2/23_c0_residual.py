"""C0 protocol dry-run: frozen base identity, folds, six-feature interface."""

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

from qe import io as qe_io  # noqa: E402
from qe.quantum.a2_structure import load_structure_data  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def c0_features(data, contexts: np.ndarray) -> np.ndarray:
    """Return (N,176,6): no labels, no future window, no eval split."""
    z = data.z[contexts]                 # N,10,16
    masks = data.masks[contexts]          # N,176,10
    cnt = masks.sum(axis=2).astype(np.float64)  # N,176
    safe = np.maximum(cnt, 1.0)[..., None]
    zm = (z[:, None, :, :] * masks[..., None]).sum(axis=2) / safe
    last_mean = zm[..., 0]
    age_mean = zm[..., 1]
    variability_mean = zm[..., 6]
    degree_mean = zm[..., 7]
    k_over_3 = cnt / 3.0
    time_sin = np.broadcast_to(z[:, 0, 10][:, None], cnt.shape)
    out = np.stack([last_mean, age_mean, variability_mean, degree_mean,
                    k_over_3, time_sin], axis=-1)
    out[cnt == 0] = 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment2/c0_residual.yaml")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.dry_run:
        raise SystemExit("C0 training is not enabled in this protocol round")
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cache = ROOT / cfg["inputs"]["cache"]["path"]
    graph = ROOT / cfg["inputs"]["graph"]["path"]
    if sha(cache) != cfg["inputs"]["cache"]["sha256"]:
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
        expected = man["selected"]["M6"]["runs"][seed]["checkpoint_sha256"]
        if sha(ck) != expected:
            raise SystemExit(f"M6 checkpoint mismatch: {key}")
    sd = load_structure_data(cache, graph)
    data = sd.data
    day = np.rint(data.ctx[:, 0] * 11).astype(int)
    eval_ctx = np.flatnonzero(data.split.eval)
    folds = []
    for f in cfg["folds"]:
        fit = np.flatnonzero(np.isin(day, f["fit_days"]) & data.split.train)
        pred = np.flatnonzero(np.isin(day, f["predict_days"]) & data.split.train)
        if len(fit) == 0 or len(pred) == 0:
            raise SystemExit(f"empty fold: {f['id']}")
        folds.append({"id": f["id"], "fit_contexts": int(len(fit)), "predict_contexts": int(len(pred))})
    train = np.flatnonzero(data.split.train)
    val = np.flatnonzero(data.split.val)
    feats = c0_features(data, np.concatenate([train, val]))
    feature_sha = hashlib.sha256(feats.tobytes()).hexdigest()
    out = {
        "status": "c0_protocol_dry_run_no_training_no_eval",
        "cache_sha256": sha(cache), "graph_sha256": sha(graph),
        "m6_manifest_sha256": sha(man_path),
        "m6_candidate_hash": man["selected"]["M6"]["candidate_hash"],
        "m6_checkpoints_verified": 3,
        "split_counts": {"train": int(len(train)), "validation": int(len(val)),
                         "evaluation": int(len(eval_ctx))},
        "folds": folds,
        "feature_shape": list(feats.shape),
        "feature_sha256": feature_sha,
        "feature_names": cfg["features"]["per_candidate"],
        "evaluation_read": False,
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
