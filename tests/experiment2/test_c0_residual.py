"""C0 protocol regression tests: folds, raw features, leakage and empty-set rules."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.quantum.features import (  # noqa: E402
    build_quantum_features, load_cache, split_cache,
)


def _module():
    spec = importlib.util.spec_from_file_location("c0_residual", ROOT / "scripts/experiment2/23_c0_residual.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fixture():
    cache = load_cache(ROOT / "reports/09_set_cache_full_088cac8d.npz")
    cfg = yaml.safe_load((ROOT / "configs/experiment2/c0_residual.yaml").read_text(encoding="utf-8"))
    return cache, cfg


def test_folds_cover_days_0_to_5_without_overlap():
    cache, cfg = _fixture()
    mod = _module()
    counts = {}
    for f in cfg["folds"]:
        _, pred = mod.fold_indices(cache, f)
        days = mod.context_days(cache)[pred]
        for d in days:
            counts[int(d)] = counts.get(int(d), 0) + 1
    assert sorted(counts) == [0, 1, 2, 3, 4, 5]
    assert set(counts.values()) == {36}


def test_fold_scaler_does_not_use_predict_days():
    cache, cfg = _fixture()
    mod = _module()
    feats = build_quantum_features(cache["z"], cache["masks"])
    domain = mod.seen_nonempty(cache)
    f = cfg["folds"][0]
    fit, pred = mod.fold_indices(cache, f)
    a = mod.fit_fold_scaler(feats, fit, domain)
    perturbed = feats.copy()
    perturbed[pred] += 1e6
    b = mod.fit_fold_scaler(perturbed, fit, domain)
    assert np.array_equal(a.mean, b.mean)
    assert np.array_equal(a.std, b.std)


def test_c0_raw_features_equal_v1_builder():
    cache, _ = _fixture()
    mod = _module()
    a = build_quantum_features(cache["z"], cache["masks"])
    b = mod.build_quantum_features(cache["z"], cache["masks"])
    assert np.array_equal(a, b)
    split = split_cache(cache["ctx"])
    ctx = np.concatenate([np.flatnonzero(split.train), np.flatnonzero(split.val)])
    assert mod.array_sha(a[ctx]) == "97b097c892bb86e89f06df7d3b56237b363bdc2e2841e0e9d7df33454be1622b"


def test_unseen_and_empty_residual_are_zero():
    cache, _ = _fixture()
    mod = _module()
    labels = cache["labels"]
    base = np.random.default_rng(0).normal(size=labels.shape)
    domain = mod.seen_nonempty(cache)
    r = mod.residual_targets(labels, base, domain)
    assert np.all(r[:, ~domain] == 0.0)
    labels2 = labels.copy()
    labels2[:, ~domain] += 12345.0
    r2 = mod.residual_targets(labels2, base, domain)
    assert np.array_equal(r, r2)


def test_dry_run_does_not_claim_eval_use():
    path = ROOT / "reports/experiment2/c0/dry_run.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["evaluation_labels_used"] is False
    assert d["evaluation_predictions_used"] is False
    assert d["seen_nonempty_candidates"] == 140
