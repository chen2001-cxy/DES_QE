"""Tests for manifest-driven evaluation planning and identity checks."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _load_runner():
    spec = importlib.util.spec_from_file_location("eval_manifest", ROOT / "scripts/experiment2/12_evaluate_manifest.py")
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
    payload = {"run_id": "M1_test", "model": "M1", "seed": 0,
               "checkpoint_sha256": "a" * 64, "selection_manifest_sha256": "m" * 64}
    (rdir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
    assert mod.complete("M1_test", "M1", 0, "a" * 64, "m" * 64)
    assert not mod.complete("M1_test", "M1", 1, "a" * 64, "m" * 64)
    assert not mod.complete("M1_test", "M1", 0, "b" * 64, "m" * 64)
    assert not mod.complete("M1_test", "M1", 0, "a" * 64, "n" * 64)
