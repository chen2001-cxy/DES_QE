"""只读核验指标：时间轴、数值分布、节点对齐、原始邻接结构。

这些函数只做观测与汇总，不修改任何数据；产物是 JSON 报告与终端摘要。

阅读提示
--------
- 只做只读核验并汇总成 JSON，不修改数据；`01_check_data.py` 调用它。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import io as qe_io


def file_fingerprint(path: Path) -> dict:
    """文件名、大小、修改时间与 sha256。"""
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "size_mb": round(stat.st_size / 1024 / 1024, 3),
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
        "sha256": qe_io.sha256_file(path),
    }


def time_axis_summary(timestamps: pd.DatetimeIndex) -> dict:
    """采样间隔、重复时间戳、时间断点。"""
    values = timestamps.values.astype("datetime64[s]").astype(np.int64)
    diffs = np.diff(values).astype(np.int64)
    unique, counts = np.unique(diffs, return_counts=True)
    mode_gap = int(unique[int(np.argmax(counts))]) if unique.size else 0
    gaps = []
    for idx in np.flatnonzero(diffs != mode_gap):
        gaps.append(
            {
                "after_step": int(idx),
                "after_time": str(timestamps[idx]),
                "gap_seconds": int(diffs[idx]),
            }
        )
    duplicated = int(len(timestamps) - len(np.unique(values)))
    return {
        "n_steps": int(len(timestamps)),
        "start": str(timestamps[0]),
        "end": str(timestamps[-1]),
        "span_days": round(float((values[-1] - values[0]) / 86400.0), 3),
        "is_monotonic_increasing": bool(np.all(diffs > 0)),
        "interval_mode_seconds": mode_gap,
        "interval_unique_seconds": [int(v) for v in unique],
        "n_interval_changes": int(len(gaps)),
        "gaps": gaps[:20],
        "n_duplicate_timestamps": duplicated,
    }


def value_summary(values: np.ndarray, sentinel: float = 0.0) -> dict:
    """数值范围、非有限值、哨兵值（缺失标记）比例。"""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    sentinel_mask = finite & (values == sentinel)
    return {
        "shape": [int(s) for s in values.shape],
        "dtype": str(values.dtype),
        "min": round(float(np.nanmin(values)), 6),
        "max": round(float(np.nanmax(values)), 6),
        "mean": round(float(np.nanmean(values)), 6),
        "n_nan": int(np.isnan(values).sum()),
        "n_inf": int(np.isinf(values).sum()),
        "n_negative": int((finite & (values < 0)).sum()),
        "n_sentinel": int(sentinel_mask.sum()),
        "sentinel_rate": round(float(sentinel_mask.mean()), 6),
        "n_unique": int(np.unique(values[finite]).size),
    }


def node_alignment_summary(
    frame_ids: list[str],
    adj_ids: list[str],
    locations: pd.DataFrame,
    ids_txt: list[str] | None = None,
) -> dict:
    """HDF5 列、邻接节点顺序、坐标表、ids.txt 是否指向同一批节点。"""
    frame_set, adj_set = set(frame_ids), set(adj_ids)
    loc_ids = locations["sensor_id"].tolist()
    loc_set = set(loc_ids)
    ordered_equal = list(frame_ids) == list(adj_ids)
    result = {
        "n_hdf_columns": len(frame_ids),
        "n_adj_nodes": len(adj_ids),
        "n_location_rows": len(loc_ids),
        "hdf_equals_adj_order": bool(ordered_equal),
        "hdf_minus_adj": sorted(frame_set - adj_set)[:10],
        "adj_minus_hdf": sorted(adj_set - frame_set)[:10],
        "locations_missing": sorted(frame_set - loc_set)[:10],
        "locations_extra": sorted(loc_set - frame_set)[:10],
    }
    if ids_txt is not None:
        txt_set = set(ids_txt)
        result.update(
            {
                "n_ids_txt": len(ids_txt),
                "ids_txt_equals_hdf": bool(txt_set == frame_set),
                "ids_txt_minus_hdf": sorted(txt_set - frame_set)[:10],
                "hdf_minus_ids_txt": sorted(frame_set - txt_set)[:10],
            }
        )
    return result


def adjacency_summary(adj: np.ndarray, node_ids: list[str]) -> dict:
    """原始邻接（未做任何处理）：对称性、自环、度数、孤立节点。"""
    adj = np.asarray(adj, dtype=np.float64)
    diag = np.diag(adj)
    weights = adj[adj != 0]
    off_diag = adj - np.diag(diag)
    row_deg = (off_diag != 0).sum(axis=1)
    return {
        "shape": [int(s) for s in adj.shape],
        "n_nonzero": int((adj != 0).sum()),
        "n_unique_weights": int(np.unique(weights).size),
        "weight_min": round(float(weights.min()), 6) if weights.size else None,
        "weight_max": round(float(weights.max()), 6) if weights.size else None,
        "is_symmetric": bool(np.allclose(adj, adj.T)),
        "self_loop_min": round(float(diag.min()), 6),
        "self_loop_max": round(float(diag.max()), 6),
        "n_self_loops": int((diag != 0).sum()),
        "asymmetric_pairs": int(np.sum((adj != adj.T) & ((adj != 0) | (adj.T != 0))) // 2),
        "n_zero_degree_nodes": int((row_deg == 0).sum()),
        "isolated_nodes": [node_ids[i] for i in np.flatnonzero(row_deg == 0)],
        "degree_min": int(row_deg.min()),
        "degree_median": float(np.median(row_deg)),
        "degree_max": int(row_deg.max()),
    }


def read_ids_txt(path: Path) -> list[str]:
    """graph_sensor_ids.txt 可能写成一行逗号分隔，也可能每行一个。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    tokens = [tok.strip() for tok in text.replace("\n", ",").split(",")]
    return [tok for tok in tokens if tok]
