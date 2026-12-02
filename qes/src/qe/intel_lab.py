"""Intel Lab 实验一（G 系列）的只读解析与数据集构建。

G-0 协议：`docs/stage2/IntelLab实验一扩展协议_草稿_2026-11-16.md`。
本模块只负责把原始 gzip 文本按冻结规则转成 `02` 的产物契约；不实现选择/重建。

解析规则（冻结）
----------------
- 原始行按**单个空格**切分，恒为 8 个字段；空字符串是缺测，不能 `split()`。
- 列：date, time, 包序号, mote, temperature, humidity, light, voltage。
- R1：温度精确字符串 ``122.153`` 为预登记的操作性故障值，删除；
- R2/R3：空字符串、非有限值判缺失；
- R4：其余极端值保留。
- 5 分钟格为左闭右开 ``[t, t+300s)``；同一节点同一格取有效温度中位数；不插值。
"""

from __future__ import annotations

import gzip
import hashlib
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from qe import checks
from qe import graph as qe_graph
from qe import io as qe_io
from qe.splits import TimeSplit, apply_scaler, fit_scaler

SENTINEL = "122.153"
TRAIN_STEPS = 3744
VAL_STEPS = 1152
TEST_STEPS = 1728
STEPS = TRAIN_STEPS + VAL_STEPS + TEST_STEPS
STEPS_PER_DAY = 288


def _parse_time(date: str, clock: str) -> datetime:
    return datetime.fromisoformat(f"{date} {clock}")


def load_coords(path: Path) -> dict[int, tuple[float, float]]:
    coords: dict[int, tuple[float, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        coords[int(parts[0])] = (float(parts[1]), float(parts[2]))
    return coords


def load_connectivity(path: Path) -> tuple[list[tuple[int, int, float]], int]:
    edges: list[tuple[int, int, float]] = []
    bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 3:
            bad += 1
            continue
        edges.append((int(parts[0]), int(parts[1]), float(parts[2])))
    return edges, bad


def verify_source_hashes(cfg: dict, root: Path) -> dict:
    """02 运行前校验三个原始文件；不一致立即拒绝。"""
    expected = cfg["source"]["sha256"]
    mapping = {"data": "data", "coords": "coords", "connectivity": "connectivity"}
    identity = {}
    for key, path_key in mapping.items():
        path = root / cfg["source"][path_key]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected[key]:
            raise ValueError(f"原始文件哈希不一致：{path} 期望 {expected[key]}，实际 {actual}")
        identity[key] = {"path": str(path.relative_to(root)).replace("\\", "/"), "expected": expected[key], "actual": actual}
    return identity


def extreme_summary(values_raw: np.ndarray, valid: np.ndarray, split, node_ids: list[int]) -> dict:
    """按划分与节点统计聚合后的极端温度；供 G-3 核验误差分子贡献。"""
    thresholds = {"gt_100": 100.0, "gt_50": 50.0, "lt_0": 0.0, "lt_minus_20": -20.0}
    by_split = {}
    for name in ("train", "val", "test"):
        part = split.get(name)
        block = values_raw[part]
        mask = valid[part]
        total = int(mask.sum())
        counts = {key: int(((block > thr) & mask).sum()) if key.startswith("gt") else int(((block < thr) & mask).sum()) for key, thr in thresholds.items()}
        by_split[name] = {"thresholds": counts, "valid_cells": total, "share": {key: (counts[key] / total if total else 0.0) for key in counts}}
    by_node = {}
    for i, node in enumerate(node_ids):
        column = values_raw[:, i]
        mask = valid[:, i]
        by_node[str(node)] = {key: int(((column > thr) & mask).sum()) if key.startswith("gt") else int(((column < thr) & mask).sum()) for key, thr in thresholds.items()}
    return {"by_split": by_split, "by_node": by_node}


def build_values(
    data_path: Path,
    node_ids: list[int],
    start: datetime,
    steps: int,
    bin_seconds: int = 300,
    sentinel: str = SENTINEL,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """流式解析并聚合；返回 (values_raw, valid_mask, audit)。"""
    index = {node: i for i, node in enumerate(node_ids)}
    buckets: dict[tuple[int, int], list[float]] = {}
    audit = {
        "rows": 0,
        "bad_field_count": 0,
        "sentinel_dropped": 0,
        "empty_or_bad_dropped": 0,
        "outside_window": 0,
        "unknown_node": 0,
        "used_records": 0,
    }
    end = start + timedelta(seconds=bin_seconds * steps)
    with gzip.open(data_path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            audit["rows"] += 1
            parts = line.rstrip("\r\n").split(" ")
            if len(parts) != 8:
                audit["bad_field_count"] += 1
                continue
            mote, temp_text = parts[3], parts[4]
            if mote == "" or temp_text == "":
                audit["empty_or_bad_dropped"] += 1
                continue
            if temp_text == sentinel:
                audit["sentinel_dropped"] += 1
                continue
            try:
                temp = float(temp_text)
                stamp = _parse_time(parts[0], parts[1])
            except ValueError:
                audit["empty_or_bad_dropped"] += 1
                continue
            if not math.isfinite(temp):
                audit["empty_or_bad_dropped"] += 1
                continue
            try:
                node_index = index[int(mote)]
            except (KeyError, ValueError):
                audit["unknown_node"] += 1
                continue
            if stamp < start or stamp >= end:
                audit["outside_window"] += 1
                continue
            step = int((stamp - start).total_seconds() // bin_seconds)
            buckets.setdefault((step, node_index), []).append(temp)
            audit["used_records"] += 1

    values_raw = np.full((steps, len(node_ids)), np.nan, dtype=np.float32)
    for (step, node_index), values in buckets.items():
        values_raw[step, node_index] = float(np.median(values))
    valid = np.isfinite(values_raw)
    audit["bins"] = int(valid.sum())
    audit["node_bin_pairs"] = len(buckets)
    audit["max_records_per_bin"] = max((len(v) for v in buckets.values()), default=0)
    return values_raw, valid, audit


def build_artifacts(cfg: dict, root: Path) -> dict:
    source = cfg["source"]
    source_identity = verify_source_hashes(cfg, root)
    coords = load_coords(root / source["coords"])
    edges, bad_edges = load_connectivity(root / source["connectivity"])

    # 只解析一遍原始数据，确定有温度的节点；随后按最终节点集再聚合。
    candidate_ids = sorted(coords)
    start = datetime.fromisoformat(cfg["window"]["start"])
    steps = int(cfg["window"]["days"]) * STEPS_PER_DAY
    if steps != STEPS:
        raise ValueError(f"C′ 窗口应为 {STEPS} 步，配置给出 {steps}")

    # 先确定数据中出现的节点（不保留 55/56/57/58 与损坏 id）。
    seen: set[int] = set()
    with gzip.open(root / source["data"], "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\r\n").split(" ")
            if len(parts) != 8 or parts[3] == "" or parts[4] == "":
                continue
            try:
                seen.add(int(parts[3]))
            except ValueError:
                continue
    exclude = {int(x) for x in cfg["nodes"].get("exclude", [])}
    node_ids = [node for node in candidate_ids if node in seen and node not in exclude]
    if len(node_ids) != 52:
        raise ValueError(f"最终节点应为 52 个，实际 {len(node_ids)}：{node_ids}")

    values_raw, valid, audit = build_values(
        root / source["data"], node_ids, start, steps, sentinel=str(cfg["missing"]["sentinel_exact"])
    )
    if values_raw.shape != (STEPS, 52):
        raise ValueError(f"矩阵形状应为 {(STEPS, 52)}，实际 {values_raw.shape}")

    split = TimeSplit(
        n=STEPS,
        ratios=(TRAIN_STEPS / STEPS, VAL_STEPS / STEPS, TEST_STEPS / STEPS),
        train=slice(0, TRAIN_STEPS),
        val=slice(TRAIN_STEPS, TRAIN_STEPS + VAL_STEPS),
        test=slice(TRAIN_STEPS + VAL_STEPS, STEPS),
    )
    split.check()

    train_valid = np.zeros_like(valid)
    train_valid[split.train] = valid[split.train]
    scaler = fit_scaler(values_raw, train_valid, mode="hybrid", std_mode="raw")
    values = apply_scaler(values_raw, valid, scaler)
    if not np.isfinite(values).all():
        raise ValueError("标准化后出现非有限值")

    # 官方 connectivity：0 号排除、限制到最终节点、去自环、max 对称化。
    pos = {node: i for i, node in enumerate(node_ids)}
    raw = np.zeros((len(node_ids), len(node_ids)), dtype=np.float64)
    for src, dst, weight in edges:
        if src in pos and dst in pos:
            raw[pos[src], pos[dst]] = weight
    noloop = qe_graph.strip_self_loops(raw)
    sym = qe_graph.symmetrize(noloop, cfg["graph"]["symmetrize"])
    isolated = qe_graph.isolated_nodes(sym)
    adj = np.array(sym, copy=True)
    if cfg["graph"].get("keep_self_loops"):
        np.fill_diagonal(adj, 1.0)
    adj_rw = qe_graph.row_normalize(adj)
    laplacian = qe_graph.normalized_laplacian(sym)
    edge_index = qe_graph.edge_index(adj)
    n_comp, labels = qe_graph.components(sym)
    positive = sym[sym > 0]
    fallback_weight = float(positive.min()) if positive.size else 0.0

    timestamps = pd.DatetimeIndex([start + timedelta(seconds=300 * i) for i in range(STEPS)])

    extremes = extreme_summary(values_raw, valid, split, node_ids)
    return {
        "dataset": cfg["dataset"],
        "node_ids": node_ids,
        "timestamps": timestamps,
        "values": values,
        "values_raw": values_raw,
        "valid_mask": valid,
        "split": split,
        "split_mode": "explicit_dates",
        "scaler": scaler,
        "excluded_nodes": [],
        "adj": adj,
        "adj_noloop": sym,
        "adj_sym_noloop": sym,
        "fallback_weight": fallback_weight,
        "adj_rw": adj_rw,
        "laplacian": laplacian,
        "edge_index": edge_index,
        "isolated_before": isolated,
        "fallback_edges": [],
        "n_components": n_comp,
        "component_labels": labels,
        "raw_adj_summary": checks.adjacency_summary(raw, node_ids),
        "config": cfg,
        "config_path": Path(cfg["_config_path"]),
        "intel_lab_audit": {**audit, "connectivity_bad_rows": bad_edges},
        "source_identity": source_identity,
        "intel_lab_extremes": extremes,
    }
