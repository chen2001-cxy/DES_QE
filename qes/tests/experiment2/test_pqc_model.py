"""Minimal PQC V1 model checks; no data training."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
qml = pytest.importorskip("pennylane")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.classical import SameInputMLP  # noqa: E402
from qe.quantum.features import (  # noqa: E402
    build_quantum_features,
    fit_standardizer,
    load_cache,
    split_cache,
)
from qe.quantum.pqc import PQCConfig, PQCSetModel  # noqa: E402

CACHE = ROOT / "reports" / "09_set_cache_full_088cac8d.npz"


def _inputs():
    if not CACHE.exists():
        pytest.skip("METR-LA set cache is not available")
    data = load_cache(CACHE)
    features = build_quantum_features(data["z"], data["masks"])
    split = split_cache(data["ctx"])
    scaler = fit_standardizer(features[split.train])
    raw = features[:2, [0, 1]].reshape(-1, 6)
    raw_empty = np.repeat(features[:2, 0], 2, axis=0)
    x = scaler.transform(raw)
    empty = scaler.transform(raw_empty)
    return torch.tensor(x, dtype=torch.float64), torch.tensor(empty, dtype=torch.float64)


def test_pqc_forward_empty_anchor_and_gradient():
    x, empty = _inputs()
    model = PQCSetModel(PQCConfig(n_qubits=6, n_layers=2, ring=True))
    pred = model(x, empty)
    assert pred.shape == (4,)
    assert torch.isfinite(pred).all()
    assert torch.allclose(pred[0], torch.tensor(0.0, dtype=torch.float64), atol=1e-12)

    loss = pred.sum()
    loss.backward()
    assert model.weights.grad is not None
    assert torch.isfinite(model.weights.grad).all()
    assert float(model.weights.grad.norm()) > 0.0

    before = model.weights.detach().clone()
    torch.optim.Adam(model.parameters(), lr=0.01).step()
    assert not torch.equal(model.weights.detach(), before)


def test_same_input_mlp_empty_anchor():
    x, empty = _inputs()
    model = SameInputMLP(hidden=8).double()
    pred = model(x, empty)
    assert pred.shape == (4,)
    assert torch.isclose(pred[0], torch.zeros((), dtype=pred.dtype), atol=1e-6)

def test_two_data_reuploads_and_cnot_ablation_are_not_identical():
    x, empty = _inputs()
    ring = PQCSetModel(PQCConfig(n_qubits=6, n_layers=2, ring=True))
    plain = PQCSetModel(PQCConfig(n_qubits=6, n_layers=2, ring=False))
    plain.load_state_dict(ring.state_dict())

    angles = (np.pi / 2.0) * torch.tanh(x)
    tape = qml.workflow.construct_tape(ring._qnode)(angles, ring.weights)
    assert sum(op.name == "AngleEmbedding" for op in tape.operations) == 2

    pred_ring = ring(x, empty)
    pred_plain = plain(x, empty)
    nonempty = [1, 3]
    assert not torch.allclose(pred_ring[nonempty], pred_plain[nonempty], atol=1e-12)

    ring.zero_grad()
    plain.zero_grad()
    pred_ring[nonempty].sum().backward()
    pred_plain[nonempty].sum().backward()
    assert not torch.allclose(ring.weights.grad, plain.weights.grad, atol=1e-12)
