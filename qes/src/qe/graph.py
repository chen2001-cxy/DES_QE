"""图结构处理：对称化、孤立节点回退、连通分量、拉普拉斯与边索引。

所有节点选择方法必须共用同一张图。这里把"怎么从原始有向邻接得到统一图"
写成函数，并在产物里保存每一步的中间结果，避免下游各写一套。

阅读提示
--------
- 图流程：对称化（max）→ 去自环 → 找孤立节点 → 给孤立节点补弱边 → 行归一化/拉普拉斯。
- 717804 在原始图里孤立，补 3 条 0.1001 弱边使其可参与重建，但组合分析时排除。
- 拉普拉斯是 I - D^{-1/2} W D^{-1/2}，对称、半正定，最大特征值 ≤ 2。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as _connected_components

EARTH_RADIUS_M = 6_371_008.8


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """节点两两之间的大圆距离（米）。输入为角度制。"""
    lat_rad = np.radians(np.asarray(lat, dtype=np.float64))
    lon_rad = np.radians(np.asarray(lon, dtype=np.float64))
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad)[:, None] * np.cos(lat_rad)[None, :] * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def symmetrize(adj: np.ndarray, how: str = "max") -> np.ndarray:
    """把有向邻接变成无向邻接。

    how="max"：两点间只要任一方向有边就算有边（默认，保留原始 0/1 权重）；
    how="mean"：取两方向平均，单向边权重变为 0.5。
    """
    adj = np.asarray(adj, dtype=np.float64)
    if how == "max":
        return np.maximum(adj, adj.T)
    if how == "mean":
        return 0.5 * (adj + adj.T)
    raise ValueError(f"未知对称化方式 {how!r}，可选 max / mean")


def strip_self_loops(adj: np.ndarray) -> np.ndarray:
    """去掉对角自环，返回新矩阵。"""
    out = np.array(adj, dtype=np.float64, copy=True)
    np.fill_diagonal(out, 0.0)
    return out


def degrees(adj: np.ndarray) -> np.ndarray:
    """加权度（按行求和）。"""
    return np.asarray(adj, dtype=np.float64).sum(axis=1)


def isolated_nodes(adj: np.ndarray) -> np.ndarray:
    """没有任何邻居的节点下标（要求传入已去自环的邻接）。"""
    return np.flatnonzero(degrees(adj) <= 0.0)


def components(adj: np.ndarray) -> tuple[int, np.ndarray]:
    """无向连通分量：返回 (分量个数, 每个节点的分量标签)。"""
    graph = csr_matrix((adj != 0).astype(np.int8))
    n_comp, labels = _connected_components(graph, directed=False)
    return int(n_comp), labels


def knn_adjacency(coords: tuple[np.ndarray, np.ndarray], k: int) -> np.ndarray:
    """按球面距离构造对称 kNN 图（0/1 权重，无自环）。"""
    lat, lon = coords
    dist = haversine_matrix(lat, lon)
    np.fill_diagonal(dist, np.inf)
    n = dist.shape[0]
    k = min(k, n - 1)
    adj = np.zeros((n, n), dtype=np.float64)
    nearest = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    adj[rows, nearest.ravel()] = 1.0
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 0.0)
    return adj


@dataclass(frozen=True)
class FallbackEdge:
    """为孤立节点补出的一条无向边。"""

    node: int
    neighbor: int
    distance_m: float

    def as_dict(self, node_ids: list[str]) -> dict:
        return {
            "node": node_ids[self.node],
            "node_index": int(self.node),
            "neighbor": node_ids[self.neighbor],
            "neighbor_index": int(self.neighbor),
            "distance_m": round(float(self.distance_m), 2),
        }


def attach_fallback_edges(
    adj: np.ndarray,
    coords: tuple[np.ndarray, np.ndarray],
    nodes: np.ndarray,
    k: int,
    weight: float,
) -> tuple[np.ndarray, list[FallbackEdge]]:
    """只给孤立节点补边：每个孤立节点取球面距离最近的 k 个节点。

    ``weight`` 建议取原始邻接中的最小正权重（DCRNN 的核阈值 0.1），
    这样回退边只是"最弱的连接"，不会把一个远离路网的传感器强行拉进主簇。
    只改动孤立节点的邻域，其余边保持原样。
    """
    out = np.array(adj, dtype=np.float64, copy=True)
    added: list[FallbackEdge] = []
    if len(nodes) == 0:
        return out, added

    lat, lon = coords
    dist = haversine_matrix(lat, lon)
    np.fill_diagonal(dist, np.inf)
    k = min(k, dist.shape[0] - 1)
    for node in np.asarray(nodes, dtype=int):
        nearest = np.argsort(dist[node])[:k]
        for neighbor in nearest:
            if out[node, neighbor] == 0.0:
                out[node, neighbor] = weight
                out[neighbor, node] = weight
                added.append(FallbackEdge(int(node), int(neighbor), float(dist[node, neighbor])))
    return out, added


def row_normalize(adj: np.ndarray) -> np.ndarray:
    """行归一化（随机游走矩阵），零行保持为零行。"""
    adj = np.asarray(adj, dtype=np.float64)
    row_sum = adj.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.divide(adj, row_sum, out=np.zeros_like(adj), where=row_sum > 0)
    return norm


def normalized_laplacian(adj_no_loop: np.ndarray) -> np.ndarray:
    """对称归一化拉普拉斯 L = I - D^{-1/2} W D^{-1/2}（W 不含自环）。"""
    adj = strip_self_loops(adj_no_loop)
    deg = adj.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    scaled = adj * inv_sqrt[:, None] * inv_sqrt[None, :]
    return np.eye(adj.shape[0], dtype=np.float64) - scaled


def edge_index(adj: np.ndarray) -> np.ndarray:
    """返回 (2, E) 的 int32 边索引，包含自环（若邻接含自环）。"""
    src, dst = np.nonzero(np.asarray(adj) != 0)
    return np.vstack([src, dst]).astype(np.int32)


def graph_summary(adj: np.ndarray, node_ids: list[str], n_comp: int, labels: np.ndarray) -> dict:
    """给报告用的图统计。"""
    no_loop = strip_self_loops(adj)
    deg = degrees(no_loop)
    nnz = int((no_loop != 0).sum())
    sizes = np.bincount(labels) if len(labels) else np.array([], dtype=int)
    return {
        "n_nodes": int(adj.shape[0]),
        "n_edges_undirected": nnz // 2,
        "density": float(nnz / (adj.shape[0] * (adj.shape[0] - 1))),
        "has_self_loops": bool(np.all(np.diag(adj) != 0)),
        "degree_min": round(float(deg.min()), 4),
        "degree_max": round(float(deg.max()), 4),
        "degree_median": round(float(np.median(deg)), 4),
        "degree_mean": round(float(deg.mean()), 4),
        "isolated_nodes": [node_ids[i] for i in np.flatnonzero(deg <= 0)],
        "n_components": int(n_comp),
        "component_sizes": [int(s) for s in np.sort(sizes)[::-1][:10]],
    }
