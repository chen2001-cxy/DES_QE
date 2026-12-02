"""Tests for QK-I2 selection and diagnostics helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.kernel import NystromKRR, kernel_matrix, rbf_gamma  # noqa: E402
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


def test_kernel_diagnostics_match_direct_centered_kernel():
    rng = np.random.default_rng(10)
    K_nm = rng.normal(size=(12, 5))
    K_mm = np.eye(5) + 0.1 * rng.normal(size=(5, 5))
    K_mm = (K_mm + K_mm.T) / 2.0
    y = rng.normal(size=12)
    d = kernel_diagnostics(K_nm, K_mm, y)
    vals, vecs = np.linalg.eigh(K_mm + 1e-8 * np.eye(5))
    inv_sqrt = (vecs * (1.0 / np.sqrt(np.maximum(vals, 1e-8)))) @ vecs.T
    Phi = K_nm @ inv_sqrt
    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    y_c = y - y.mean()
    G = Phi_c.T @ Phi_c
    eig = np.sort(np.maximum(np.linalg.eigvalsh(G), 0.0))[::-1]
    exp_rank = int(np.searchsorted(np.cumsum(eig) / eig.sum(), 0.95) + 1)
    Kc = Phi_c @ Phi_c.T
    num = float(np.sum(Kc * np.outer(y_c, y_c)))
    den = float(np.linalg.norm(Kc, "fro") * np.linalg.norm(np.outer(y_c, y_c), "fro"))
    assert d["effective_rank_95"] == exp_rank
    assert np.isclose(d["centered_kta"], num / den)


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


def _full_module():
    spec = importlib.util.spec_from_file_location("qk_full", ROOT / "scripts/experiment2/16_run_qk0_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_five_kernels_small_end_to_end_chain():
    mod = _full_module()
    rng = np.random.default_rng(11)
    n_train, n_val, n_land, n_ctx, n_cand = 8, 4, 3, 2, 176
    X_train = rng.normal(size=(n_train, 6))
    X_val = rng.normal(size=(n_val, 6))
    X_land = rng.normal(size=(n_land, 6))
    X_ctx = [rng.normal(size=(n_cand, 6)) for _ in range(n_ctx)]
    empty_val = rng.normal(size=(n_val, 6))
    empty_ctx = [rng.normal(size=(6,)) for _ in range(n_ctx)]
    y_train = rng.normal(size=n_train)
    y_val = rng.normal(size=n_val)
    labels = rng.normal(size=(n_ctx, n_cand))
    domains = {k: {"full": np.arange(n_cand)} for k in (1, 2, 3)}
    data = SimpleNamespace(domains=domains)
    gamma = rbf_gamma(X_train)
    for kind in ("qk_a", "qk_b", "rbf", "poly", "linear"):
        blocks, cost = mod.compute_kernel_blocks(kind, X_train, X_val, X_land, X_ctx,
                                                 empty_val, empty_ctx, gamma)
        assert blocks["K_ctx0"].shape == (n_ctx, n_land)
        model = NystromKRR(lam=1.0).fit(blocks["K_nm"], blocks["K_mm"], y_train)
        val_pred = model.predict(blocks["K_val"]) - model.predict(blocks["K_val0"])
        ctx_pred = mod.predict_contexts(model, blocks["K_ctx"], blocks["K_ctx0"])
        metrics = mod.validation_metrics(ctx_pred, labels, data)
        assert val_pred.shape == (n_val,)
        assert ctx_pred.shape == (n_ctx, n_cand)
        assert np.isfinite(metrics["validation_regret"])
        assert cost["nbytes_total"] > 0

def test_gate_assessment_uses_preset_thresholds():
    mod = _full_module()
    cfg = yaml.safe_load((ROOT / "configs/experiment2/qk0.yaml").read_text(encoding="utf-8"))
    def entry(regret, std=0.01, rank=10):
        return {"validation": {"validation_regret": regret},
                "diagnostics": {"mm_offdiag_std": std, "effective_rank_95": rank},
                "cost": {"train_landmark_seconds": 1.0, "validation_seconds": 1.0, "context_seconds": 1.0}}
    result = {"rbf": entry(0.05), "poly": entry(0.06), "linear": entry(0.07),
              "qk_a": entry(0.052), "qk_b": entry(0.08)}
    g = mod.assess_gates(result, cfg)
    assert g["best_classical_validation_regret"] == 0.05
    assert g["quantum_kernels"]["qk_a"]["pass"] is True
    assert g["quantum_kernels"]["qk_b"]["pass"] is False
    result["qk_a"] = entry(0.052, std=1e-5)
    assert mod.assess_gates(result, cfg)["quantum_kernels"]["qk_a"]["pass"] is False


def test_qk_i2_dry_run_does_not_create_output(capsys):
    spec = importlib.util.spec_from_file_location("qk_full", ROOT / "scripts/experiment2/16_run_qk0_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.plan(yaml.safe_load((ROOT / "configs/experiment2/qk0.yaml").read_text(encoding="utf-8")),
                 load_index(ROOT / "data_processed/experiment2/metr_la/qk0/qk0_index_seed2026.npz"),
                 ROOT / "data_processed/experiment2/metr_la/qk0/qk0_index_seed2026.npz")
    rc = mod.main(["--dry-run"])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    out = Path(dry["output_dir"])
    assert out.name.startswith("full_")
    assert dry["mode"] == "dry-run"
