"""Grid plan identity and resumable-run tests."""

from __future__ import annotations

import json
import shutil
import sys
import uuid

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.grid import file_sha256, inspect_run, plan_identity  # noqa: E402


@pytest.fixture
def workdir():
    root = ROOT / "runs/experiment2/_unit_tmp"
    root.mkdir(exist_ok=True)
    d = root / uuid.uuid4().hex
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _row(seed=0):
    return {"run_id": "M1_abc_f47d2b8b_s0", "run_dir": "unused",
            "model": "M1", "candidate_hash": "a" * 64, "seed": seed}


def _identity():
    return {"config_sha256": "c", "cache_sha256": "h", "index_sha256": "i"}


def _write_run(workdir: Path):
    d = workdir / "run"
    d.mkdir()
    (d / "checkpoint.pt").write_bytes(b"checkpoint")
    (d / "validation.json").write_text("{}", encoding="utf-8")
    meta = {"run_id": "M1_abc_f47d2b8b_s0", "model": "M1", "candidate_hash": "a" * 64,
            "seed": 0, **_identity(), "checkpoint_sha256": file_sha256(d / "checkpoint.pt")}
    (d / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def test_complete_run_is_skipped_and_incomplete_rejected(workdir):
    row = _row()
    d = _write_run(workdir)
    assert inspect_run(d, row, _identity()) == "complete"
    d2 = workdir / "empty"
    d2.mkdir()
    assert inspect_run(d2, row, _identity()) == "incomplete"
    assert inspect_run(workdir / "absent", row, _identity()) == "missing"


def test_stale_plan_identity_is_detected():
    plan = {"config_sha256": "c", "cache_sha256": "h", "index_sha256": "i"}
    assert plan_identity(plan) == plan
    assert plan_identity(plan) != {**plan, "cache_sha256": "old"}


def test_changed_run_identity_is_incomplete(workdir):
    row = _row()
    d = _write_run(workdir)
    assert inspect_run(d, row, {**_identity(), "cache_sha256": "other"}) == "incomplete"


def test_missing_validation_is_incomplete(workdir):
    row = _row()
    d = _write_run(workdir)
    (d / "validation.json").unlink()
    assert inspect_run(d, row, _identity()) == "incomplete"
