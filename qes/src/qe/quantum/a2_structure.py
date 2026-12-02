"""A2-1: structural encoder and shared-representation heads."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from qe.quantum.experiment import ExperimentData, load_experiment_data
from qe.quantum.pqc import PQCConfig, PQCSetModel


@dataclass
class StructureData:
    data: ExperimentData
    x_pool: np.ndarray
    masks: np.ndarray
    node_index: np.ndarray
    a_pool: np.ndarray
    d_pool: np.ndarray
    ctx: np.ndarray
    labels: np.ndarray
    labels_raw: np.ndarray
    label_scale: float
    pool_index: np.ndarray

    def assert_no_eval_leak(self) -> None:
        train = np.flatnonzero(self.data.split.train)
        val = np.flatnonzero(self.data.split.val)
        ev = np.flatnonzero(self.data.split.eval)
        assert not set(train.tolist()) & set(ev.tolist())
        assert not set(val.tolist()) & set(ev.tolist())


def hop_distance_pools(adj: np.ndarray, pool_nodes: np.ndarray,
                       unreachable_sentinel: float = 1.0) -> np.ndarray:
    """Unweighted graph-hop distance per pool; unreachable pairs get a finite sentinel."""
    from scipy.sparse.csgraph import shortest_path
    hops = shortest_path(adj > 0, directed=False, unweighted=True)
    d_pool = hops[pool_nodes[:, :, None], pool_nodes[:, None, :]].astype(np.float64)
    n = d_pool.shape[1]
    pair_mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(pair_mask, False)
    off = d_pool[:, pair_mask]
    finite = off[np.isfinite(off)]
    denom = float(finite.max()) + 1.0 if finite.size else 1.0
    d_pool = d_pool / denom
    bad = ~np.isfinite(d_pool)
    d_pool[bad] = unreachable_sentinel
    d_pool[:, np.arange(n), np.arange(n)] = 0.0
    return d_pool


def load_structure_data(cache_path: str | Path, graph_path: str | Path,
                        holdout_seed: int = 2026) -> StructureData:
    data = load_experiment_data(cache_path, holdout_seed=holdout_seed)
    cache = np.load(cache_path, allow_pickle=True)
    adj = np.load(graph_path).astype(np.float64)
    pool_nodes = np.asarray(cache["pool_nodes"], dtype=np.int64)  # (3, 10)
    pool_index = cache["ctx"][:, 4].astype(np.int64)
    node_index = pool_nodes[pool_index]  # (414, 10)
    a_pool = adj[pool_nodes[:, :, None], pool_nodes[:, None, :]]  # (3,10,10)
    d_pool = hop_distance_pools(adj, pool_nodes)
    out = StructureData(
        data=data,
        x_pool=data.z.astype(np.float64),
        masks=cache["masks"].astype(bool),
        node_index=node_index,
        a_pool=a_pool,
        d_pool=d_pool,
        ctx=data.ctx.astype(np.float64),
        labels=data.labels.astype(np.float64) / float(data.label_scale),
        labels_raw=data.labels.astype(np.float64),
        label_scale=float(data.label_scale),
        pool_index=pool_index,
    )
    out.assert_no_eval_leak()
    return out


class SymmetricPairEncoder(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())

    def forward(self, hi, hj, a_ij, d_ij):
        # hi/hj: (..., H), a/d: (...,).  Symmetric by construction.
        return self.net(torch.cat([hi + hj, torch.abs(hi - hj),
                                   a_ij.unsqueeze(-1), d_ij.unsqueeze(-1)], dim=-1))


class StructureEncoder(nn.Module):
    def __init__(self, n_nodes: int = 207, node_dim: int = 16, hidden: int = 32,
                 latent: int = 6):
        super().__init__()
        self.node_emb = nn.Embedding(n_nodes, 16)
        self.node_net = nn.Sequential(
            nn.Linear(node_dim + 16 + 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.pair_net = SymmetricPairEncoder(hidden)
        self.ctx_net = nn.Sequential(nn.Linear(5, 8), nn.ReLU())
        self.fuse = nn.Sequential(
            nn.Linear(4 * hidden + 8, 64), nn.ReLU(),
            nn.Linear(64, latent))
        self.pair_i, self.pair_j = np.triu_indices(10, k=1)

    def forward(self, x_pool, mask, node_index, a_pool, d_pool, ctx):
        """x_pool (B,10,16), mask (B,S,10), node_index (B,10), ctx (B,5)."""
        b, s, n = mask.shape
        xi = x_pool[:, None, :, :].expand(b, s, n, -1)
        ei = self.node_emb(node_index)[:, None, :, :].expand(b, s, n, -1)
        mi = mask.unsqueeze(-1).to(x_pool.dtype)
        h = self.node_net(torch.cat([xi, ei, mi], dim=-1))  # B,S,10,H
        cnt = mask.sum(dim=-1, keepdim=True).clamp_min(1).to(h.dtype)
        z_mean = (h * mi).sum(dim=2) / cnt
        z_max = torch.where(mask.unsqueeze(-1), h, torch.full_like(h, -1e9)).max(dim=2).values
        z_max = torch.where(cnt > 0, z_max, torch.zeros_like(z_max))

        ii = torch.as_tensor(self.pair_i, device=h.device)
        jj = torch.as_tensor(self.pair_j, device=h.device)
        hi, hj = h[:, :, ii], h[:, :, jj]
        a = a_pool[:, ii, jj].unsqueeze(1).expand(b, s, -1)
        d = d_pool[:, ii, jj].unsqueeze(1).expand(b, s, -1)
        r = self.pair_net(hi, hj, a, d)  # B,S,45,H
        pm = mask[:, :, ii] & mask[:, :, jj]
        pm_f = pm.to(r.dtype)
        pc = pm_f.sum(dim=-1, keepdim=True).clamp_min(1)
        r_mean = (r * pm_f.unsqueeze(-1)).sum(dim=2) / pc
        r_max = torch.where(pm.unsqueeze(-1), r, torch.full_like(r, -1e9)).max(dim=2).values
        pair_ok = pm.sum(dim=-1, keepdim=True) > 0
        r_mean = torch.where(pair_ok, r_mean, torch.zeros_like(r_mean))
        r_max = torch.where(pair_ok, r_max, torch.zeros_like(r_max))

        c = self.ctx_net(ctx)[:, None, :].expand(b, s, -1)
        z = self.fuse(torch.cat([z_mean, z_max, r_mean, r_max, c], dim=-1))
        empty = mask.sum(dim=-1, keepdim=True) == 0
        return torch.where(empty, torch.zeros_like(z), z), {
            "z_pair_mean": r_mean, "z_pair_max": r_max, "empty": empty.squeeze(-1)}


class MLPHead(nn.Module):
    def __init__(self, latent: int = 6, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def value(self, x):
        return self.net(x).squeeze(-1)

    def forward(self, x, empty):
        # x: (B,S,6), empty: (B,1,6); subtract only along the set axis
        out = self.value(x) - self.value(empty)
        assert out.shape == x.shape[:-1], (out.shape, x.shape[:-1])
        return out


class PQCHead(nn.Module):
    def __init__(self, ring: bool, init_scale: float = 0.01):
        super().__init__()
        self.model = PQCSetModel(PQCConfig(ring=ring, init_scale=float(init_scale)))

    def forward(self, x, empty):
        flat = x.reshape(-1, x.shape[-1])
        empty_flat = empty.reshape(-1, empty.shape[-1])
        empty_tiled = empty_flat[:, None, :].expand_as(x).reshape(-1, x.shape[-1])
        return self.model(flat, empty_tiled).reshape(x.shape[:-1])


@dataclass
class LatentStandardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        mean = self.mean if x.ndim == 2 else self.mean.reshape(1, 1, -1)
        std = self.std if x.ndim == 2 else self.std.reshape(1, 1, -1)
        return (x - mean) / std

    def empty(self, batch: int) -> np.ndarray:
        return ((np.zeros((batch, 1, self.mean.size), dtype=np.float64)
                 - self.mean.reshape(1, 1, -1)) / self.std.reshape(1, 1, -1))


def fit_latent_standardizer(latents: np.ndarray, nonempty: np.ndarray | None = None) -> LatentStandardizer:
    values = latents if nonempty is None else latents[nonempty]
    axes = (0, 1) if values.ndim == 3 else (0,)
    mean = values.mean(axis=axes)
    std = values.std(axis=axes)
    std = np.where(std < 1e-8, 1.0, std)
    return LatentStandardizer(mean=mean, std=std)


def array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
