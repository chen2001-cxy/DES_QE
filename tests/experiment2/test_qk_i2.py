"""Tests for QK-I2 selection and diagnostics helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.quantum.qk0 import kernel_diagnostics, load_index, select_lambda  # noqa: E402


def test_select_lambda_uses_validation_regret_then_mae_then_order():
    lambdas = [0.001, 0.01, 0.1]
    rows = [
        {"lambda": 0.001, "validation_regret": 0.2, "validation_sample_mae": 0.1},
        {"lambda": 0.01, "validation_regret": 0.2, "validation_sample_mae": 0.05},
        {"lambda": 0.1, "validation_regret": 0.1, "validation_sample_mae": 0.5},
    ]
    assert select_lambda(rows, lambdas)["lambda"] == 0.1
    rows[2]["validation_regret"] = 0.2
    assert select_lambda(rows, lambdas)["lambda"] == 0.01
    rows[1]["validation_sample_mae"] = 0.05
    rows[0]["validation_sample_mae"] = 0.05
    assert select_lambda(rows, lambdas)["lambda"] == 0.001


def test_kernel_diagnostics_shapes_and_tolerance():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(20, 6))
    L = rng.normal(size=(6, 6))
    K_nm = X @ L.T
    K_mm = L @ L.T + np.eye(6)
    y = rng.normal(size=20)
    d = kernel_diagnostics(K_nm, K_mm, y, eps=1e-8)
    assert d["n_train"] == 20
    assert d["n_landmarks"] == 6
    assert np.isfinite(d["mm_condition_number_jitter"])
    assert 0.0 <= d["centered_kta"] <= 1.0 + 1e-12
    assert d["effective_rank_95"] >= 1


def test_qk_i2_plan_uses_fixed_counts_and_no_eval():
    cfg = yaml.safe_load((ROOT / "configs/experiment2/qk0.yaml").read_text(encoding="utf-8"))
    index = load_index(ROOT / cfg["index"])
    spec = importlib.util.spec_from_file_location("qk_full", ROOT / "scripts/experiment2/16_run_qk0_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.plan(cfg, index, ROOT / cfg["index"])
    assert p["checks"]["train"] == 512
    assert p["checks"]["validation"] == 256
    assert p["checks"]["landmarks"] == 128
    assert p["checks"]["validation_contexts"] == 9
    assert p["checks"]["evaluation_contexts"] == 0
    assert p["kernel_calls_per_quantum_kernel"] == 351360


def test_qk_i2_dry_run_does_not_create_output():
    cfg = yaml.safe_load((ROOT / "configs/experiment2/qk0.yaml").read_text(encoding="utf-8"))
    index = load_index(ROOT / cfg["index"])
    spec = importlib.util.spec_from_file_location("qk_full", ROOT / "scripts/experiment2/16_run_qk0_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.plan(cfg, index, ROOT / cfg["index"])
    out = Path(p["output_dir"])
    assert not out.exists()
    rc = mod.main(["--dry-run"])
    assert rc == 0
    assert not out.exists()
