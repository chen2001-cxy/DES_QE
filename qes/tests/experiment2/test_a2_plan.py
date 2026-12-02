"""Identity/plan tests for A2-2; no training."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()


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
    manifest = json.loads((ROOT / cfg["classic_reference"]["M6"]["source_manifest"]).read_text(encoding="utf-8"))
    ref = cfg["classic_reference"]["M6"]
    for seed, sha in ref["checkpoint_sha256"].items():
        assert manifest["selected"]["M6"]["runs"][seed[-1]]["checkpoint_sha256"] == sha


def test_selection_uses_regret_then_mae_then_order():
    spec = importlib.util.spec_from_file_location("a2_full", ROOT / "scripts/experiment2/20_a2_full.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    scores = {0: {"regret": 1.0, "mae": 2.0}, 1: {"regret": 1.0, "mae": 1.0},
              2: {"regret": 0.9, "mae": 9.0}}
    assert mod.choose(scores, [0, 1, 2]) == 2
    assert mod.choose({0: scores[0], 1: scores[1]}, [0, 1]) == 1


def test_runtime_hard_checks():
    mod = _module()
    cfg = yaml.safe_load((ROOT / "configs/experiment2/a2_formal.yaml").read_text(encoding="utf-8"))
    assert mod.enforce_runtime(cfg)["evaluation_closed"] is True
    bad = {**cfg, "data": {**cfg["data"], "evaluation_closed": False}}
    try:
        mod.enforce_runtime(bad)
    except SystemExit:
        pass
    else:
        raise AssertionError("evaluation_closed=False must be rejected")
