"""C0 protocol regression tests: folds, raw features, leakage and empty-set rules."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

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
    f = cfg["folds"][0]
    fit, pred = mod.fold_indices(cache, f)
    a_mean, a_std = mod.fit_node_scaler(cache["z"], fit)
    perturbed = cache["z"].copy()
    perturbed[pred] += 1e6
    b_mean, b_std = mod.fit_node_scaler(perturbed, fit)
    assert np.array_equal(a_mean, b_mean)
    assert np.array_equal(a_std, b_std)


def test_prediction_fold_labels_do_not_change_label_scale():
    cache, cfg = _fixture()
    mod = _module()
    f = cfg["folds"][0]
    _, pred = mod.fold_indices(cache, f)
    a = mod.prepare_fold(cache, cfg, f, 0)["scale"]
    cache2 = dict(cache)
    cache2["labels"] = cache["labels"].copy()
    cache2["labels"][pred] += 12345.0
    b = mod.prepare_fold(cache2, cfg, f, 0)["scale"]
    assert a == b


def test_validate_fold_refuses_archived_identity_after_code_change():
    """代码字节变化后，validate_fold 必须拒绝旧身份产物，而不是默默接受。"""
    mod = _module()
    with pytest.raises(SystemExit, match="fold identity mismatch"):
        mod.validate_fold(ROOT / "configs/experiment2/c0_residual.yaml", 0, "fold1")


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


def test_oof_precheck_shape_and_empty_residual():
    import numpy as np
    root = ROOT / "runs/experiment2/c0/oof/seed0"
    d = root / "fold1"
    assert not (root / "fold1.staging").exists()
    p = np.load(d / "predictions.npz")
    assert p["base_raw"].shape == (72, 176)
    assert np.isfinite(p["base_raw"]).all()
    assert p["residual_raw_all"].shape == (72, 176)
    assert p["residual_train"].shape == (72, 176)
    assert float(abs(p["residual_train"][:, 0]).max()) == 0.0


def test_oof_raw_scale_roundtrip():
    import numpy as np
    d = np.load(ROOT / "runs/experiment2/c0/oof/seed0/fold1/predictions.npz")
    pre = np.load(ROOT / "runs/experiment2/c0/oof/seed0/fold1/preprocess.npz")
    dom = d["domain"]
    r = d["residual_raw_all"][:, dom]
    assert np.allclose(r, d["labels_raw"][:, dom] - d["base_raw"][:, dom])
    assert np.array_equal(d["residual_train"][:, ~dom], np.zeros_like(d["residual_train"][:, ~dom]))
    assert float(pre["label_scale"]) > 0


def test_resume_rejects_identity_mismatch():
    mod = _module()
    root = ROOT / "runs/experiment2/c0/oof"
    stage = root / "seed99" / "fold1.staging"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "identity.json").write_text("{}", encoding="utf-8")
    try:
        mod.fit_oof(ROOT / "configs/experiment2/c0_residual.yaml", 99, "fold1", 2, True, None)
    except SystemExit:
        pass
    else:
        raise AssertionError("identity mismatch must be rejected")
    finally:
        import shutil
        shutil.rmtree(root / "seed99", ignore_errors=True)


def test_staging_is_not_formal_result():
    root = ROOT / "runs/experiment2/c0/oof/seed0"
    assert (root / "fold1").exists()
    assert not (root / "fold1.staging").exists()


def test_c0_probe_summary_has_pairing_and_failed_gate():
    import json
    s = json.loads((ROOT / "reports/experiment2/c0/probe_summary.json").read_text(encoding="utf-8"))
    assert s["primary_probe"] in ("ridge", "mlp")
    assert s["gate"]["passed"] is False
    assert s["evaluation_labels_used"] is False
    assert len(s["ridge"]) == 3 and len(s["mlp"]) == 3


def test_dry_run_does_not_claim_eval_use():
    path = ROOT / "reports/experiment2/c0/dry_run.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d["evaluation_labels_used"] is False
    assert d["evaluation_predictions_used"] is False
    assert d["seen_nonempty_candidates"] == 140
