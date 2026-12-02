"""Tests for quantum kernels, Nyström KRR and QK-0 index."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.experiment import load_experiment_data  # noqa: E402
from qe.quantum.kernel import NystromKRR, empty_anchor, kernel_call_count, kernel_matrix, rbf_gamma  # noqa: E402
from qe.quantum.qk0 import build_index, load_index, save_index  # noqa: E402

CACHE = ROOT / "reports/09_set_cache_full_088cac8d.npz"


def test_quantum_kernel_properties_and_ab_difference():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3, 6))
    for kind in ("qk_a", "qk_b"):
        K = kernel_matrix(X, X, kind)
        assert np.allclose(np.diag(K), 1.0, atol=1e-10)
        assert np.allclose(K, K.T, atol=1e-10)
        assert K.min() >= -1e-10 and K.max() <= 1.0 + 1e-10
        assert np.linalg.eigvalsh((K + K.T) / 2).min() >= -1e-9
    assert np.max(np.abs(kernel_matrix(X, X, "qk_a") - kernel_matrix(X, X, "qk_b"))) > 1e-8


def test_poly_definition_and_empty_anchor():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2, 6))
    expected = ((X @ X.T) / 6.0 + 1.0) ** 2
    assert np.allclose(kernel_matrix(X, X, "poly"), expected)
    pred = np.array([[1.0, 2.0, 3.0]])
    anchor = empty_anchor(pred, np.array([1.0]))
    assert anchor[0, 0] == 0.0


def test_kernel_call_counts_include_empty_anchors():
    assert kernel_call_count(32, 16, 8, 3) == 4824
    assert kernel_call_count(512, 256, 128, 9) == 351360


def test_rbf_gamma_is_frozen_across_blocks():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(8, 6))
    gamma = rbf_gamma(X)
    full = kernel_matrix(X, X, "rbf", gamma)
    block = kernel_matrix(X[:3], X[3:], "rbf", gamma)
    assert np.allclose(block, full[:3, 3:])


def test_nystrom_uses_all_training_labels():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(12, 4))
    L = rng.normal(size=(5, 4))
    gamma = rbf_gamma(X)
    K_nm = kernel_matrix(X, L, "rbf", gamma)
    K_mm = kernel_matrix(L, L, "rbf", gamma)
    y = rng.normal(size=12)
    model = NystromKRR(lam=1.0).fit(K_nm, K_mm, y)
    pred = model.predict(K_nm)
    y2 = y.copy(); y2[-1] += 1.0
    pred2 = NystromKRR(lam=1.0).fit(K_nm, K_mm, y2).predict(K_nm)
    assert not np.allclose(pred, pred2)


def test_nystrom_save_load_prediction_consistency():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(10, 4)); L = rng.normal(size=(4, 4))
    gamma = rbf_gamma(X)
    K_nm = kernel_matrix(X, L, "rbf", gamma); K_mm = kernel_matrix(L, L, "rbf", gamma)
    y = rng.normal(size=10)
    model = NystromKRR(lam=1.0).fit(K_nm, K_mm, y)
    buf = io.BytesIO()
    np.savez(buf, **model.state_dict())
    buf.seek(0)
    restored = NystromKRR.from_state_dict(dict(np.load(buf)))
    assert np.allclose(model.predict(K_nm), restored.predict(K_nm))


def test_qk0_index_repeatable_and_excludes_evaluation():
    if not CACHE.exists():
        pytest.skip("cache missing")
    data = load_experiment_data(CACHE)
    cache = np.load(CACHE, allow_pickle=True)
    a = build_index(data, cache, seed=2026)
    b = build_index(data, cache, seed=2026)
    for key in ("train_contexts", "train_subsets", "validation_contexts",
                "validation_samples_contexts", "validation_samples_subsets", "landmarks"):
        assert np.array_equal(a[key], b[key])
    assert len(a["train_contexts"]) == 512
    assert len(a["validation_samples_contexts"]) == 256
    assert len(a["landmarks"]) == 128
    assert len(a["validation_contexts"]) == 9
    assert len(a["evaluation_contexts"]) == 0
    assert np.array_equal(a["orders"], np.array([1, 2, 3]))
    assert set(a["train_contexts"]).issubset(set(np.flatnonzero(data.split.train)))
    assert set(a["validation_contexts"]).issubset(set(np.flatnonzero(data.split.val)))
    assert np.all(data.subset_sizes[a["train_subsets"]] > 0)
    assert np.all(data.subset_sizes[a["validation_samples_subsets"]] > 0)
    work = ROOT / "tmp"
    work.mkdir(exist_ok=True)
    path = work / "qk0_index_test.npz"
    try:
        save_index(path, a)
        loaded = load_index(path)
        assert np.array_equal(loaded["train_contexts"], a["train_contexts"])
    finally:
        path.unlink(missing_ok=True)
