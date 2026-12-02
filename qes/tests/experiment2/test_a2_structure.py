"""Tests for A2 structure encoder and shared-representation interface."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.a2_structure import (  # noqa: E402
    MLPHead, PQCHead, StructureEncoder, SymmetricPairEncoder, array_sha256,
    fit_latent_standardizer, hop_distance_pools,
)


def _inputs(b=1, s=3):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(b, 10, 16, generator=g, dtype=torch.float64)
    mask = torch.zeros(b, s, 10, dtype=torch.bool)
    mask[:, 0, [0, 2, 4]] = True
    mask[:, 1, [1]] = True
    node_index = torch.arange(10, dtype=torch.long).repeat(b, 1)
    a = torch.rand(b, 10, 10, generator=g, dtype=torch.float64)
    a = (a + a.transpose(1, 2)) / 2
    d = torch.rand(b, 10, 10, generator=g, dtype=torch.float64)
    d = (d + d.transpose(1, 2)) / 2
    ctx = torch.randn(b, 5, generator=g, dtype=torch.float64)
    return x, mask, node_index, a, d, ctx


def test_permutation_invariance_of_pool_order():
    enc = StructureEncoder().double().eval()
    x, mask, ni, a, d, c = _inputs()
    p = torch.tensor([2, 0, 1, 3, 4, 5, 6, 7, 8, 9])
    with torch.no_grad():
        z, _ = enc(x, mask, ni, a, d, c)
        z2, _ = enc(x[:, p], mask[:, :, p], ni[:, p], a[:, p][:, :, p], d[:, p][:, :, p], c)
    assert torch.allclose(z, z2, atol=1e-10)


def test_symmetric_pair_encoder_swap():
    enc = SymmetricPairEncoder(8).double()
    hi = torch.randn(2, 3, 8, dtype=torch.float64)
    hj = torch.randn(2, 3, 8, dtype=torch.float64)
    a = torch.rand(2, 3, dtype=torch.float64)
    d = torch.rand(2, 3, dtype=torch.float64)
    assert torch.allclose(enc(hi, hj, a, d), enc(hj, hi, a, d), atol=1e-12)


def test_empty_and_single_pair_pooling():
    enc = StructureEncoder().double().eval()
    x, mask, ni, a, d, c = _inputs()
    empty = torch.zeros_like(mask)
    single = torch.zeros_like(mask)
    single[:, 0, 0] = True
    with torch.no_grad():
        z_empty, _ = enc(x, empty, ni, a, d, c)
        _, parts = enc(x, single, ni, a, d, c)
    assert torch.equal(z_empty, torch.zeros_like(z_empty))
    assert torch.equal(parts["z_pair_mean"], torch.zeros_like(parts["z_pair_mean"]))
    assert torch.equal(parts["z_pair_max"], torch.zeros_like(parts["z_pair_max"]))


def test_frozen_encoder_gets_no_gradient():
    enc = StructureEncoder().double().eval().requires_grad_(False)
    head = MLPHead().double()
    x = torch.randn(4, 1, 6, dtype=torch.float64)
    e = torch.randn(4, 1, 6, dtype=torch.float64)
    loss = torch.mean((head(x, e) - 1.0) ** 2)
    loss.backward()
    assert all(p.grad is None for p in enc.parameters())
    assert any(p.grad is not None for p in head.parameters())


def test_pqc_head_init_scale_and_pair_copy():
    a = PQCHead(ring=True, init_scale=0.005).double()
    b = PQCHead(ring=True, init_scale=0.010).double()
    wa = a.state_dict()["model.weights"]
    wb = b.state_dict()["model.weights"]
    assert not torch.allclose(wa, wb)
    paired = PQCHead(ring=False, init_scale=0.005).double()
    paired.load_state_dict(a.state_dict())
    assert torch.allclose(paired.state_dict()["model.weights"], wa)
    assert torch.allclose(paired.state_dict()["model.w_q"], a.state_dict()["model.w_q"])


def test_head_output_shapes_and_anchor():
    for head in (MLPHead().double(), PQCHead(False).double(), PQCHead(True).double()):
        x = torch.randn(4, 7, 6, dtype=torch.float64)
        e = torch.randn(4, 1, 6, dtype=torch.float64)
        out = head(x, e)
        assert out.shape == (4, 7)
        anchored = head(e.expand(4, 7, 6), e)
        assert torch.allclose(anchored, torch.zeros_like(anchored), atol=1e-12)
    # A batch with one candidate must also keep (B,1), not cross-broadcast.
    x1 = torch.randn(512, 1, 6, dtype=torch.float64)
    e1 = torch.randn(512, 1, 6, dtype=torch.float64)
    for head in (MLPHead().double(), PQCHead(False).double(), PQCHead(True).double()):
        assert head(x1, e1).shape == (512, 1)


def test_hop_distance_uses_unweighted_hops_and_sentinel():
    adj = np.zeros((3, 3), dtype=np.float64)
    adj[0, 1] = adj[1, 0] = 0.9
    adj[0, 2] = adj[2, 0] = 0.1
    d = hop_distance_pools(adj, np.array([[0, 1, 2]]))
    # 0-1 and 0-2 are one hop; 1-2 are two hops; no zero sentinel.
    assert np.isclose(d[0, 0, 1], d[0, 0, 2])
    assert d[0, 1, 2] > d[0, 0, 1]
    assert d[0, 0, 1] > 0
    isolated = np.zeros((4, 4), dtype=np.float64)
    isolated[0, 1] = isolated[1, 0] = 1.0
    d2 = hop_distance_pools(isolated, np.array([[0, 1, 2, 3]]))
    assert np.isclose(d2[0, 0, 2], 1.0)
    assert d2[0, 0, 2] > d2[0, 0, 1]


def test_same_representation_hash_and_standardizer_train_only():
    lat = np.random.default_rng(2).normal(size=(3, 5, 6))
    nonempty = np.ones((3, 5), dtype=bool)
    scaler = fit_latent_standardizer(lat, nonempty)
    a = scaler.transform(lat)
    b = scaler.transform(lat)
    assert array_sha256(a) == array_sha256(b)
    rng = np.random.default_rng(3)
    train = rng.normal(size=(4, 6))
    scaler2 = fit_latent_standardizer(train)
    assert scaler2.mean.shape == (6,)
    assert scaler2.transform(train).shape == (4, 6)
    assert scaler2.transform(train.reshape(1, 4, 6)).shape == (1, 4, 6)
    changed = np.vstack([train, rng.normal(size=(4, 6)) * 100])
    scaler3 = fit_latent_standardizer(changed)
    assert not np.allclose(scaler2.mean, scaler3.mean)
