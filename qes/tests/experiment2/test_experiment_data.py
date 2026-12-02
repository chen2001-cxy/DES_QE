"""Data/index/checkpoint checks for the PQC V1 training chain."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.experiment import load_experiment_data, make_run_id, per_context_regret  # noqa: E402
from qe.quantum.identity import candidate_hash, grid_candidates  # noqa: E402
from qe.quantum.features import load_cache  # noqa: E402
from qe.quantum.pqc import PQCConfig, PQCSetModel  # noqa: E402
from qe.quantum.train import build_model, evaluate_predictions, predict_scores, regret_by_k  # noqa: E402

CACHE = ROOT / "reports" / "09_set_cache_full_088cac8d.npz"


def _data():
    if not CACHE.exists():
        pytest.skip("METR-LA set cache is not available")
    return load_experiment_data(CACHE)


def test_index_domains_exclude_unseen_from_training():
    data = _data()
    assert int(data.holdout.sum()) == 35
    assert int(data.seen.sum()) == 141
    assert [len(data.domains[k]["full"]) for k in (1, 2, 3)] == [10, 45, 120]
    assert [len(data.domains[k]["seen"]) for k in (1, 2, 3)] == [8, 36, 96]
    assert [len(data.domains[k]["unseen"]) for k in (1, 2, 3)] == [2, 9, 24]
    assert not data.seen[data.holdout].any()


def test_standardizer_uses_only_seen_train_data():
    data = _data()
    raw = np.load(CACHE, allow_pickle=True)
    from qe.quantum.features import build_quantum_features, split_cache, Standardizer
    q = build_quantum_features(raw["z"], raw["masks"])
    split = split_cache(raw["ctx"])
    expected = q[split.train][:, data.seen].mean(axis=(0, 1), keepdims=True)
    assert np.allclose(data.qscaler.mean.reshape(1, -1), expected.reshape(1, -1))


def test_tie_break_uses_fixed_candidate_index():
    labels = np.zeros((1, 176))
    labels[0, 3] = 1.0
    domains = {1: {"full": np.arange(10), "seen": np.arange(10), "unseen": np.array([], int)},
               2: {"full": np.arange(10, 55)},
               3: {"full": np.arange(55, 175)}}
    pred = np.zeros((1, 176))
    result = regret_by_k(pred, labels, domains, "full")
    assert result[1] == pytest.approx(1.0)


def test_checkpoint_roundtrip_preserves_forward():
    data = _data()
    x = torch.tensor(data.qfeatures[:2, 1], dtype=torch.float64)
    empty = torch.tensor(data.qempty[:2], dtype=torch.float64)
    model = PQCSetModel(PQCConfig(n_qubits=6, n_layers=2, ring=True))
    before = model(x, empty).detach()
    state = model.state_dict()
    restored = PQCSetModel(PQCConfig(n_qubits=6, n_layers=2, ring=True))
    restored.load_state_dict(state)
    after = restored(x, empty).detach()
    assert torch.allclose(before, after)


def test_run_id_includes_model_and_seed():
    assert make_run_id("M1", "a" * 64, "b" * 64, 0) == "M1_aaaaaaaa_bbbbbbbb_s0"
    assert make_run_id("M5", "a" * 64, "b" * 64, None) == "M5_aaaaaaaa_bbbbbbbb"

def test_set_models_batch_and_full_prediction():
    data = _data()
    ctx = np.arange(2)
    for model_id in ("M4", "M6"):
        model = build_model(model_id, hidden=8)
        scores = predict_scores(model_id, model, data, ctx, np.arange(3))
        assert scores.shape == (2, 3)

        full = predict_scores(model_id, model, data, ctx, np.arange(176))
        assert full.shape == (2, 176)

        empty_mask = np.zeros((2, 1, 10), dtype=bool)
        empty_scores = model(
            torch.tensor(np.repeat(data.z[ctx][:, None, :, :], 1, axis=1).reshape(-1, 10, 16), dtype=torch.float64),
            torch.tensor(np.repeat(data.ctx[ctx], 1, axis=0), dtype=torch.float64),
            torch.tensor(empty_mask.reshape(-1, 10), dtype=torch.bool),
        )
        assert torch.allclose(empty_scores, torch.zeros_like(empty_scores), atol=1e-12)


def test_evaluation_restores_raw_utility_scale():
    data = _data()
    scaled = data.labels[:2] / data.label_scale
    raw = evaluate_predictions(data, scaled, np.array([0, 1]), scaled=True)
    assert raw["mae"] < 1e-12
    assert np.isclose(raw["mae"], 0.0)
    assert not np.isclose(np.mean(np.abs(scaled - data.labels[:2])), 0.0)

def test_set_models_optimizer_step_and_checkpoint_roundtrip():
    data = _data()
    ctx = np.array([0, 1])
    for model_id in ("M4", "M6"):
        model = build_model(model_id, hidden=8)
        z = np.repeat(data.z[ctx][:, None, :, :], 2, axis=1).reshape(-1, 10, 16)
        c = np.repeat(data.ctx[ctx], 2, axis=0)
        m = data.masks[ctx][:, :2, :].reshape(-1, 10)
        before = [p.detach().clone() for p in model.parameters()]
        pred = model(torch.tensor(z, dtype=torch.float64), torch.tensor(c, dtype=torch.float64),
                     torch.tensor(m, dtype=torch.bool))
        loss = pred.mean()
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        torch.optim.Adam(model.parameters(), lr=1e-3).step()
        assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
        with torch.no_grad():
            pred_after = model(torch.tensor(z, dtype=torch.float64), torch.tensor(c, dtype=torch.float64),
                               torch.tensor(m, dtype=torch.bool))

        state = model.state_dict()
        restored = build_model(model_id, hidden=8)
        restored.load_state_dict(state)
        with torch.no_grad():
            out = restored(torch.tensor(z, dtype=torch.float64), torch.tensor(c, dtype=torch.float64),
                           torch.tensor(m, dtype=torch.bool))
        assert torch.allclose(out, pred_after)


def test_daily_regret_is_per_context_not_global():
    labels = np.zeros((2, 10))
    labels[0, 3] = 1.0
    labels[1, 7] = 2.0
    domains = {1: {"full": np.arange(10)}}
    pred = np.zeros((2, 10))
    r = per_context_regret(pred, labels, domains[1]["full"])
    assert r.tolist() == [1.0, 2.0]


def test_candidate_hash_groups_seeds_and_pairs_m1_m2():
    base = dict(config_sha256="c", cache_sha256="h", index_sha256="i",
                lr=1e-3, init_scale=0.01, hidden=32, alpha=1.0,
                epochs=150, batch_contexts=8)
    assert candidate_hash(**base) == candidate_hash(**base)
    assert candidate_hash(**{**base, "lr": 5e-4}) != candidate_hash(**base)
    cfg = __import__("yaml").safe_load((ROOT / "configs/experiment2/pqc_v1.yaml").read_text(encoding="utf-8"))
    plan = grid_candidates(cfg, "c", "h", "i")
    assert len(plan) == 96
    assert len({(r["model"], r["candidate_hash"], r["seed"]) for r in plan}) == 96
    assert sum(r["model"] == "M1" for r in plan) == 18
    m1 = {r["candidate_hash"] for r in plan if r["model"] == "M1"}
    m2 = {r["candidate_hash"] for r in plan if r["model"] == "M2"}
    assert m1 == m2
    for cand in m1:
        assert {r["seed"] for r in plan if r["model"] == "M1" and r["candidate_hash"] == cand} == {0, 1, 2}


def test_selection_manifest_uses_production_candidate_hash():
    from qe.quantum.selection import select_manifest
    records = []
    base = dict(config_sha256="c", cache_sha256="h", index_sha256="i",
                lr=1e-3, init_scale=0.01, hidden=32, alpha=1.0,
                epochs=150, batch_contexts=8)
    for model in ("M1", "M2", "M3", "M4", "M5", "M6"):
        seeds = [None] if model == "M5" else [0, 1, 2]
        cand = candidate_hash(**base)
        for seed in seeds:
            score = 0.4 if model == "M6" else 0.5
            records.append({"model": model, "seed": seed, "candidate_hash": cand,
                            "run_id": f"{model}_{seed}", "checkpoint_sha256": "a" * 64,
                            "validation": {"mean_regret_seen": score, "mae_seen": score, "mean_regret_full": score}})
    manifest = select_manifest(records)
    assert manifest["selected"]["M2"]["candidate_hash"] == manifest["selected"]["M1"]["candidate_hash"]
    assert list(manifest["selected"]["M5"]["runs"]) == ["deterministic"]
    assert manifest["cstar"] == "M6"

def test_m5_deterministic_can_become_cstar():
    from qe.quantum.selection import select_manifest
    base = dict(config_sha256="c", cache_sha256="h", index_sha256="i",
                lr=1e-3, init_scale=0.01, hidden=32, alpha=1.0,
                epochs=150, batch_contexts=8)
    records = []
    for model in ("M1", "M2", "M3", "M4", "M5", "M6"):
        seeds = [None] if model == "M5" else [0, 1, 2]
        score = 0.2 if model == "M5" else 0.5
        cand = candidate_hash(**base)
        for seed in seeds:
            records.append({"model": model, "seed": seed, "candidate_hash": cand,
                            "run_id": f"{model}_{seed}", "checkpoint_sha256": "a" * 64,
                            "validation": {"mean_regret_seen": score, "mae_seen": score, "mean_regret_full": score}})
    manifest = select_manifest(records)
    assert manifest["cstar"] == "M5"

def test_unseen_validation_cannot_change_selection():
    from qe.quantum.selection import select_manifest
    base = dict(config_sha256="c", cache_sha256="h", index_sha256="i",
                init_scale=0.01, hidden=32, alpha=1.0, epochs=150, batch_contexts=8)
    c1 = candidate_hash(**{**base, "lr": 5e-4})
    c2 = candidate_hash(**{**base, "lr": 1e-3})
    records = []
    for model in ("M1", "M2", "M3", "M4", "M5", "M6"):
        seeds = [None] if model == "M5" else [0, 1, 2]
        for seed in seeds:
            for cand, full in ((c1, 0.0), (c2, 100.0)):
                records.append({"model": model, "seed": seed, "candidate_hash": cand,
                                "run_id": f"{model}_{seed}_{cand[:4]}", "checkpoint_sha256": "a" * 64,
                                "validation": {"mean_regret_seen": 0.5, "mae_seen": 0.5,
                                               "mae": 100.0, "mean_regret_full": full}})
    manifest = select_manifest(records)
    assert manifest["selected"]["M1"]["candidate_hash"] == min(c1, c2)
    assert manifest["selected"]["M1"]["validation_mean_regret_seen"] == 0.5
