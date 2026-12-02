"""预处理产物的统一读取接口。

下游的重建器、选择策略与高阶效用分析都应通过这里拿数据，
避免各自处理「缺失值怎么填、标准化怎么做、图用哪张」。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths as qe_paths
from .splits import TimeSplit


@dataclass
class Dataset:
    """一份已经冻结的数据协议产物。"""

    name: str
    root: Path
    node_ids: list[str]
    values: np.ndarray  # (T, N) float32，标准化后，缺失为 0
    values_raw: np.ndarray  # (T, N) float32，原始速度，缺失为 NaN
    valid_mask: np.ndarray  # (T, N) bool，原始是否有可靠真值
    timestamps: pd.DatetimeIndex
    adj: np.ndarray  # 统一图（对称、含自环、孤立节点已回退）
    adj_noloop: np.ndarray  # 统一图去自环（回退后）
    adj_sym_noloop: np.ndarray  # 仅对称化、未做孤立节点回退的图（消融用）
    adj_rw: np.ndarray  # 行归一化
    laplacian_norm: np.ndarray  # 对称归一化拉普拉斯
    edge_index: np.ndarray  # (2, E) int32，含自环
    node_is_isolated: np.ndarray  # bool，回退前的孤立标记
    split: TimeSplit
    scaler: dict
    stats: dict
    meta: dict

    # --- 便捷访问 -----------------------------------------------------
    @property
    def n_steps(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.values.shape[1])

    def split_slice(self, part: str) -> slice:
        return self.split.get(part)

    def split_range(self, part: str) -> np.ndarray:
        part_slice = self.split.get(part)
        return np.arange(part_slice.start, part_slice.stop)

    def split_timestamps(self, part: str) -> pd.DatetimeIndex:
        return self.timestamps[self.split.get(part)]

    def true_values(self, part: str) -> np.ndarray:
        """原始单位、缺失为 NaN 的真值块。"""
        return self.values_raw[self.split.get(part)]

    def evaluate_mask(self, observed: np.ndarray, part: str) -> np.ndarray:
        """未观测且原始有效的评价位置。

        ``observed`` 可以是单步的 (N,) 掩码（表示整段沿用同一选择），
        也可以是整段 (T, N) 或已经切好的 (T_part, N) 掩码。
        """
        part_slice = self.split.get(part)
        part_steps = part_slice.stop - part_slice.start
        observed_block = np.asarray(observed, dtype=bool)
        if observed_block.ndim == 1:
            if observed_block.shape != (self.n_nodes,):
                raise ValueError(f"1 维观测掩码长度应为 {self.n_nodes}，收到 {observed_block.shape}")
            observed_block = np.broadcast_to(observed_block, (part_steps, self.n_nodes))
        elif observed_block.shape == (self.n_steps, self.n_nodes):
            observed_block = observed_block[part_slice]
        elif observed_block.shape != (part_steps, self.n_nodes):
            raise ValueError(
                f"观测掩码形状 {observed_block.shape} 与 (T={part_steps}, N={self.n_nodes}) 不匹配"
            )
        return self.valid_mask[part_slice] & ~observed_block

    def missing_rate(self, part: str) -> float:
        """某一段的原始缺失率（0 值 + 非有限值）。"""
        return float(self.stats["missing_by_split"][part]["missing_rate"])


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def last_valid_before(ds: "Dataset", stop: int) -> np.ndarray:
    """区间开始前每个节点的最后一次有效观测（标准化空间）；没有记录则为 0。

    只用 ``stop`` 之前的数据，因此对验证段/测试段都是合法的历史信息。
    """
    values = ds.values[:stop]
    valid = ds.valid_mask[:stop]
    out = np.zeros(ds.n_nodes, dtype=np.float64)
    for node in range(ds.n_nodes):
        idx = np.flatnonzero(valid[:, node])
        if idx.size:
            out[node] = values[idx[-1], node]
    return out


def load_dataset(name: str = "metr-la", root: Path | None = None, processed_dir: str | None = None) -> Dataset:
    """读取 ``data/processed/<name>/`` 下的产物（旧的 ``data_processed/`` 写法自动映射）。"""
    root = Path(root) if root is not None else qe_paths.repo_root()
    if processed_dir is not None:
        out_dir = qe_paths.to_current(processed_dir, base=root)
    else:
        # 目录名用下划线（data/processed/metr_la），数据集名用连字符（metr-la），两者都接受。
        candidates = [
            qe_paths.to_current("data_processed", base=root) / name.replace("-", "_"),
            qe_paths.to_current("data_processed", base=root) / name,
        ]
        out_dir = next((c for c in candidates if c.is_dir()), candidates[0])
    if not out_dir.is_dir():
        raise FileNotFoundError(
            f"未找到预处理产物：{out_dir}；请先运行 qes/scripts/data_processing/02_build_dataset.py"
        )

    with np.load(out_dir / "dataset.npz", allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in payload.files}
    split_meta = _load_json(out_dir / "split.json")
    stats = _load_json(out_dir / "stats.json")
    meta = _load_json(out_dir / "dataset_meta.json")

    split = TimeSplit(
        n=int(split_meta["n_steps"]),
        ratios=tuple(split_meta["ratios"]),  # type: ignore[arg-type]
        train=slice(*split_meta["bounds"]["train"]),
        val=slice(*split_meta["bounds"]["val"]),
        test=slice(*split_meta["bounds"]["test"]),
    )

    return Dataset(
        name=meta["dataset"],
        root=out_dir,
        node_ids=[str(v) for v in arrays["node_ids"]],
        values=arrays["values"],
        values_raw=arrays["values_raw"],
        valid_mask=arrays["valid_mask"],
        timestamps=pd.DatetimeIndex(arrays["timestamps"]),
        adj=np.load(out_dir / "adj.npy"),
        adj_noloop=np.load(out_dir / "adj_noloop.npy"),
        adj_sym_noloop=np.load(out_dir / "adj_sym_noloop.npy"),
        adj_rw=np.load(out_dir / "adj_rw.npy"),
        laplacian_norm=np.load(out_dir / "laplacian_norm.npy"),
        edge_index=np.load(out_dir / "edge_index.npy"),
        node_is_isolated=np.load(out_dir / "node_is_isolated.npy"),
        split=split,
        scaler=stats["scaler"],
        stats=stats,
        meta=meta,
    )
