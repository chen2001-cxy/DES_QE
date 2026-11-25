"""Identity/plan tests for A2-2; no training."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _module():
    spec = importlib.util.spec_from_file_location("a2_train", ROOT / "scripts/experiment2/18_a2_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a2_plan_has_48_unique_expected_runs():
    mod = _module()
    cfg = yaml.safe_load((ROOT / "configs/experiment2/a2_formal.yaml").read_text(encoding="utf-8"))
    runs = mod.build_plan(cfg)
    assert len(runs) == 48
    assert len({r["run_id"] for r in runs}) == 48
    counts = {k: sum(r["kind"] == k for r in runs) for k in ("encoder", "E-MLP", "E-PQC-0", "E-PQC-C")}
    assert counts == {"encoder": 6, "E-MLP": 6, "E-PQC-0": 18, "E-PQC-C": 18}


def test_a2_m6_frozen_identity():
    mod = _module()
    cfg = yaml.safe_load((ROOT / "configs/experiment2/a2_formal.yaml").read_text(encoding="utf-8"))
    got = mod.validate_m6(cfg)
    assert got["manifest_sha256"] == "520d61aa83b1dfc488fe7472e4f81c2eb56b467083c263b1270ba56ff49fbf0f"
    assert got["candidate_hash"].startswith("aaf1fbfb8366")
