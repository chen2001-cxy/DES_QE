"""Tests for manifest-driven evaluation planning and identity checks."""

from __future__ import annotations

import importlib.util
import hashlib
import json
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()


def _load_runner():
    spec = importlib.util.spec_from_file_location("eval_manifest", ROOT / "scripts/experiment2/12_evaluate_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_evaluate():
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts/experiment2/03_evaluate_pqc_v1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_aggregate():
    spec = importlib.util.spec_from_file_location("aggregate", ROOT / "scripts/experiment2/05_aggregate_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def workdir():
    root = ROOT / "runs/experiment2/_unit_tmp"
    root.mkdir(exist_ok=True)
    d = root / uuid.uuid4().hex
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_manifest_has_16_checkpoints():
    manifest = json.loads((ROOT / "reports/experiment2/selection_manifest.json").read_text(encoding="utf-8"))
    runs = [run for info in manifest["selected"].values() for run in info["runs"].values()]
    assert len(runs) == 16
    assert manifest["cstar"] == "M6"
    assert manifest["selected"]["M1"]["candidate_hash"] == manifest["selected"]["M2"]["candidate_hash"]


def test_runner_complete_requires_identity(workdir):
    mod = _load_runner()
    mod.ROOT = workdir
    rdir = workdir / "reports/experiment2/M1_test"
    rdir.mkdir(parents=True)
    pred = rdir / "predictions.npz"
    pred.write_bytes(b"predictions")
    ph = hashlib.sha256(pred.read_bytes()).hexdigest()
    payload = {"run_id": "M1_test", "model": "M1", "seed": 0,
               "checkpoint_sha256": "a" * 64, "selection_manifest_sha256": "m" * 64,
               "predictions_sha256": ph}
    (rdir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    assert mod.complete("M1_test", "M1", 0, "a" * 64, "m" * 64)
    assert not mod.complete("M1_test", "M1", 1, "a" * 64, "m" * 64)
    assert not mod.complete("M1_test", "M1", 0, "b" * 64, "m" * 64)
    assert not mod.complete("M1_test", "M1", 0, "a" * 64, "n" * 64)
    pred.write_bytes(b"corrupt")
    assert not mod.complete("M1_test", "M1", 0, "a" * 64, "m" * 64)
    pred.unlink()
    assert not mod.complete("M1_test", "M1", 0, "a" * 64, "m" * 64)


def test_alignment_and_cnot_direction():
    import numpy as np
    mod = _load_aggregate()
    contexts = np.arange(4)
    days = np.array([0, 0, 1, 1])
    base = {"regret": np.array([0.1, 0.2, 0.1, 0.2]), "contexts": contexts, "days": days,
            "metrics": {"regret_full": {"1": 0.1, "2": 0.2, "3": 0.3}}}
    runs = {"M1": {"0": base, "1": base, "2": base},
            "M2": {"0": {**base, "regret": np.array([0.2, 0.3, 0.2, 0.3])},
                   "1": {**base, "regret": np.array([0.2, 0.3, 0.2, 0.3])},
                   "2": {**base, "regret": np.array([0.2, 0.3, 0.2, 0.3])}}}
    mod.assert_aligned(runs)
    out = mod.cnot_summary(runs["M1"], runs["M2"], days, reps=20)
    assert out["delta_R_M2_minus_M1"] > 0
    assert out["positive_seeds_M1_lower"] == 3
    bad = {"M1": {"0": base}, "M2": {"0": {**base, "contexts": contexts[::-1]}}}
    with pytest.raises(SystemExit):
        mod.assert_aligned(bad)

def test_atomic_savez_real_write_replace_and_hash(workdir):
    mod = _load_evaluate()
    path = workdir / "predictions.npz"
    digest = mod.atomic_savez(path, pred_raw=np.arange(6.0), contexts=np.arange(3))
    assert path.exists()
    assert not (workdir / "predictions.tmp.npz").exists()
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = np.load(path)
    assert np.array_equal(loaded["pred_raw"], np.arange(6.0))
    assert np.array_equal(loaded["contexts"], np.arange(3))
