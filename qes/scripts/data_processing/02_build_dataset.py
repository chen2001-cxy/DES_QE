"""构建 METR-LA 预处理产物（时间划分、双重掩码、标准化、统一图）。

运行：
    python scripts/data_processing/02_build_dataset.py
    python scripts/data_processing/02_build_dataset.py --config configs/metr_la.yaml --force

产物写入 config 里的 output_dir（默认 data_processed/metr_la/），
并在结束时执行一组不变量校验；任何一项失败即以非零码退出。

阅读提示
--------
输入 data/*.h5 + 图 → 输出 data_processed/metr_la_v2/（12 个产物 + dataset_meta.json）。
流程：校验 → 自然日划分 → 缺失/掉线统计 → 混合标准化 → 图处理 → 14 项校验。
--force 才会覆盖已有产物。改数据协议必须从这一步重跑。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from qe import checks, datasets  # noqa: E402
from qe import graph as qe_graph  # noqa: E402
from qe import io as qe_io  # noqa: E402
from qe.splits import (  # noqa: E402
    SPLIT_NAMES,
    apply_scaler,
    fit_scaler,
    make_day_aligned_split,
    make_split_from_dates,
    make_time_split,
    missing_summary,
    original_valid_mask,
    per_node_stats,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建预处理数据协议产物")
    parser.add_argument("--config", default="configs/metr_la.yaml")
    parser.add_argument("--force", action="store_true", help="覆盖已有产物")
    return parser.parse_args(argv)


def write_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    for key in ("dataset", "split", "missing", "standardization", "graph", "output_dir"):
        if key not in cfg:
            raise KeyError(f"配置文件缺少字段 {key!r}：{path}")
    return cfg


def build_artifacts(cfg: dict) -> dict:
    """按配置生成所有数组与元数据，但不落盘。"""
    dataset = cfg["dataset"]
    if dataset == "intel_lab":
        # G 系列：文本 gzip + 官方 connectivity，产物契约与 h5 数据集一致。
        from qe import intel_lab

        return intel_lab.build_artifacts(cfg, ROOT)
    spec = datasets.get_spec(dataset)
    paths = datasets.spec_paths(spec, ROOT)

    frame = qe_io.read_hdf_frame(paths["h5"], spec.hdf_key)
    adj_ids, adj_raw = qe_io.read_adj_pkl(paths["adj_pkl"])
    if frame.node_ids != adj_ids:
        raise ValueError("HDF5 列顺序与邻接节点顺序不一致，拒绝构建")

    locations = qe_io.read_locations(paths["locations_csv"], spec.locations_has_header)
    locations = locations.set_index("sensor_id").loc[frame.node_ids]
    coords = (locations["lat"].to_numpy(), locations["lon"].to_numpy())

    # --- 掩码与划分 ---------------------------------------------------
    sentinel = float(cfg["missing"]["sentinel"])
    valid = original_valid_mask(frame.values, sentinel)

    split_cfg = cfg["split"]
    split_mode = str(split_cfg.get("mode", "fractional"))
    if split_mode == "day_aligned":
        split = make_day_aligned_split(
            len(frame.timestamps), int(split_cfg["steps_per_day"]), tuple(split_cfg["ratios"])
        )
    elif split_mode == "fractional":
        split = make_time_split(len(frame.timestamps), tuple(split_cfg["ratios"]))
    elif split_mode == "explicit_dates":
        # 用于每天步数不恒定的数据集（PEMS-BAY 的 2017-03-12 只有 276 步）。
        split = make_split_from_dates(
            frame.timestamps, str(split_cfg["train_end"]), str(split_cfg["val_end"])
        )
    else:
        raise ValueError(f"未知划分方式 {split_mode!r}，可选 fractional / day_aligned / explicit_dates")

    # 标准化参数只由训练段有效值估计；这是防泄漏的关键一步。
    train_valid = np.zeros_like(valid)
    train_valid[split.train] = valid[split.train]
    std_cfg = cfg["standardization"]
    scaler = fit_scaler(
        frame.values,
        train_valid,
        mode=str(std_cfg.get("mode", "global")),
        std_mode=str(std_cfg.get("global_std", "raw")),
    )
    values = apply_scaler(frame.values, valid, scaler)

    values_raw = frame.values.astype(np.float32)
    values_raw[~valid] = np.nan

    # --- 图结构 -------------------------------------------------------
    sym = qe_graph.symmetrize(adj_raw, cfg["graph"]["symmetrize"])
    noloop = qe_graph.strip_self_loops(sym)
    isolated = qe_graph.isolated_nodes(noloop)

    positive = noloop[noloop > 0]
    configured_weight = cfg["graph"].get("fallback_weight", "min_positive")
    fallback_weight = (
        float(positive.min()) if configured_weight == "min_positive" else float(configured_weight)
    )

    policy = cfg["graph"]["isolated_node_policy"]
    if policy == "knn_fallback":
        adj_noloop, added = qe_graph.attach_fallback_edges(
            noloop, coords, isolated, int(cfg["graph"]["knn_k"]), fallback_weight
        )
    elif policy == "none":
        adj_noloop, added = noloop, []
    else:
        raise ValueError(f"未知孤立节点策略 {policy!r}，可选 knn_fallback / none")

    adj = np.array(adj_noloop, copy=True)
    if cfg["graph"]["keep_self_loops"]:
        np.fill_diagonal(adj, 1.0)

    adj_rw = qe_graph.row_normalize(adj)
    laplacian = qe_graph.normalized_laplacian(adj_noloop)
    edge_idx = qe_graph.edge_index(adj)
    n_comp, labels = qe_graph.components(adj_noloop)

    return {
        "dataset": dataset,
        "node_ids": frame.node_ids,
        "timestamps": frame.timestamps,
        "values": values,
        "values_raw": values_raw,
        "valid_mask": valid,
        "split": split,
        "split_mode": split_mode,
        "scaler": scaler,
        "excluded_nodes": [str(x) for x in cfg.get("combination", {}).get("exclude_nodes", [])],
        "adj": adj,
        "adj_noloop": adj_noloop,
        "adj_sym_noloop": noloop,
        "fallback_weight": fallback_weight,
        "adj_rw": adj_rw,
        "laplacian": laplacian,
        "edge_index": edge_idx,
        "isolated_before": isolated,
        "fallback_edges": added,
        "n_components": n_comp,
        "component_labels": labels,
        "raw_adj_summary": checks.adjacency_summary(adj_raw, frame.node_ids),
        "config": cfg,
        "config_path": Path(cfg["_config_path"]),
    }


def validate(art: dict) -> list[dict]:
    """一组不变量：划分、掩码、标准化、图。返回 [{name, status, detail}]。"""
    results: list[dict] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    split = art["split"]
    valid = art["valid_mask"]
    values = art["values"]
    adj = art["adj"]
    adj_noloop = art["adj_noloop"]
    scaler = art["scaler"]

    # 1. 划分结构
    try:
        split.check()
        record("split_contiguous", True, f"train/val/test = {split.bounds()}")
    except AssertionError as exc:
        record("split_contiguous", False, str(exc))

    ts = art["timestamps"]
    if art.get("split_mode") == "day_aligned":
        spd = int(art["config"]["split"]["steps_per_day"])
        starts_ok = all(str(ts[split.get(name).start].time()) == "00:00:00" for name in SPLIT_NAMES)
        lens_ok = (
            (split.train.stop - split.train.start) % spd == 0
            and (split.val.stop - split.val.start) % spd == 0
        )
        record(
            "split_day_aligned",
            starts_ok and lens_ok,
            f"三段起点均为 00:00={starts_ok}，train/val 长度为 {spd} 步的整数倍={lens_ok}",
        )
    elif art.get("split_mode") == "explicit_dates":
        # 每天步数不恒定时（PEMS-BAY 的 2017-03-12 只有 276 步），
        # 不能用“长度是 steps_per_day 的整数倍”作为判据；改为检查日期边界与连续覆盖。
        starts_ok = all(str(ts[split.get(name).start].time()) == "00:00:00" for name in SPLIT_NAMES)
        days = ts.normalize()
        parts = []
        contiguous = True
        for name in SPLIT_NAMES:
            part = split.get(name)
            uniq = pd.unique(days[part])
            contiguous = contiguous and bool(
                np.all(np.diff(uniq).astype("timedelta64[D]").astype(int) == 1)
            )
            parts.append(f"{name} {uniq[0].date()}→{uniq[-1].date()}（{len(uniq)} 天 / {part.stop - part.start} 步）")
        covered = len(pd.unique(days)) == sum(len(pd.unique(days[split.get(name)])) for name in SPLIT_NAMES)
        record(
            "split_dates_aligned",
            starts_ok and contiguous and covered,
            "；".join(parts) + f"；起点均为 00:00={starts_ok}；日期连续={contiguous}；无重复覆盖={covered}",
        )

    # 2. 标准化只用了训练段
    n_train_valid = int(valid[split.train].sum())
    record(
        "scaler_fit_on_train_only",
        scaler["n_values"] == n_train_valid,
        f"scaler 样本数 {scaler['n_values']} == 训练段有效单元数 {n_train_valid}",
    )

    # 3. 标准化后训练段应当"逐节点居中"
    train_block = values[split.train]
    train_mask = valid[split.train]
    node_means = np.array(
        [
            train_block[train_mask[:, i], i].mean() if train_mask[:, i].any() else 0.0
            for i in range(train_block.shape[1])
        ]
    )
    max_abs_mean = float(np.abs(node_means).max())
    if scaler.get("mode") == "hybrid":
        record(
            "train_centered_per_node",
            max_abs_mean < 1e-4,
            f"hybrid：逐节点均值最大绝对值 {max_abs_mean:.2e}（应≈0），"
            f"sigma_global={scaler['global_std']:.4f}（{scaler['global_std_mode']}）",
        )
    else:
        sample = train_block[train_mask]
        record(
            "train_zscore_centered",
            max_abs_mean < 1e-4 and abs(float(sample.std()) - 1.0) < 1e-3,
            f"mean={sample.mean():.3e}, std={sample.std():.6f}",
        )

    # 4. 缺失位置必须是 0 而不是 NaN，且全矩阵有限
    missing_zeroed = bool(np.all(values[~valid] == 0.0))
    record(
        "missing_cells_zeroed",
        missing_zeroed and bool(np.isfinite(values).all()),
        f"缺失单元 {int((~valid).sum())} 个，全部置 0 且矩阵有限",
    )

    # 5. 图对称、无零度节点、连通
    record("adj_symmetric", bool(np.allclose(adj, adj.T)), "邻接与转置逐元素相等")
    deg = adj_noloop.sum(axis=1)
    policy = art["config"]["graph"]["isolated_node_policy"]
    if policy == "none":
        iso = np.flatnonzero(deg <= 0)
        record(
            "isolated_policy_kept",
            bool(np.array_equal(iso, art["isolated_before"])),
            f"policy=none：保留 {iso.size} 个孤立节点（与对称化后检测结果一致）",
        )
        record(
            "components_expected",
            art["n_components"] == 1 + int(iso.size),
            f"policy=none：连通分量 {art['n_components']} = 1 + {iso.size} 个孤立单点",
        )
    else:
        record("no_isolated_nodes", bool(np.all(deg > 0)), f"去自环最小度 {deg.min():.1f}")
        record(
            "graph_connected",
            art["n_components"] == 1,
            f"连通分量 {art['n_components']}，分量大小前几位 {sorted(np.bincount(art['component_labels']).tolist(), reverse=True)[:5]}",
        )
    pre_deg = art["adj_sym_noloop"].sum(axis=1)
    pre_isolated = [art["node_ids"][i] for i in np.flatnonzero(pre_deg <= 0)]
    record(
        "isolated_detected_before_fallback",
        pre_isolated == [art["node_ids"][i] for i in art["isolated_before"]],
        f"对称化后零度节点 {pre_isolated or '无'}，回退补边 {len(art['fallback_edges'])} 条，"
        f"权重 {art['fallback_weight']:.4f}",
    )

    # 6. 边索引与邻接一致
    ei = art["edge_index"]
    nnz = int((adj != 0).sum())
    record(
        "edge_index_consistent",
        ei.shape[1] == nnz and bool(np.all(adj[ei[0], ei[1]] != 0)),
        f"edge_index {ei.shape[1]} 条 == 邻接非零 {nnz}",
    )

    # 7. 行归一化：adj_rw 由**含自环**的邻接归一化而来，孤立节点靠自环保持行和 1。
    row_sum = art["adj_rw"].sum(axis=1)
    isolated_noloop = int((adj_noloop.sum(axis=1) <= 0).sum())
    record(
        "adj_rw_rows_normalized",
        bool(np.allclose(row_sum, 1.0, atol=1e-6)),
        f"行和 min={row_sum.min():.6f}, max={row_sum.max():.6f}；"
        f"去自环后的孤立节点 {isolated_noloop} 个（无自环时要求所有节点均有非零邻边）",
    )

    # 8. 拉普拉斯对称且半正定（抽样检查特征值上界）
    lap = art["laplacian"]
    eig_max = float(np.linalg.eigvalsh(lap).max())
    record(
        "laplacian_valid",
        bool(np.allclose(lap, lap.T)) and eig_max <= 2.0 + 1e-8,
        f"对称={np.allclose(lap, lap.T)}，最大特征值 {eig_max:.6f}（归一化拉普拉斯应 ≤ 2）",
    )

    # 9. 时间轴严格递增
    ts = art["timestamps"].values.astype("datetime64[s]").astype(np.int64)
    record("timestamps_increasing", bool(np.all(np.diff(ts) > 0)), "时间戳严格递增，无重复")

    # 10. 缺失值未被当作真值
    record(
        "no_nan_in_raw_used_as_truth",
        bool(np.isnan(art["values_raw"][~valid]).all()),
        "values_raw 中缺失位置全部为 NaN，不会误当真实观测",
    )

    return results


def save(art: dict, out_dir: Path, config_path: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    split, scaler = art["split"], art["scaler"]

    np.savez_compressed(
        out_dir / "dataset.npz",
        values=art["values"],
        values_raw=art["values_raw"],
        valid_mask=art["valid_mask"],
        timestamps=art["timestamps"].values,
        node_ids=np.asarray(art["node_ids"]),
    )
    np.save(out_dir / "adj.npy", art["adj"].astype(np.float32))
    np.save(out_dir / "adj_noloop.npy", art["adj_noloop"].astype(np.float32))
    np.save(out_dir / "adj_sym_noloop.npy", art["adj_sym_noloop"].astype(np.float32))
    np.save(out_dir / "adj_rw.npy", art["adj_rw"].astype(np.float32))
    np.save(out_dir / "laplacian_norm.npy", art["laplacian"].astype(np.float32))
    np.save(out_dir / "edge_index.npy", art["edge_index"])
    np.save(out_dir / "node_is_isolated.npy", np.isin(np.arange(len(art["node_ids"])), art["isolated_before"]))
    excluded = set(art.get("excluded_nodes", []))
    allowed = np.array([node not in excluded for node in art["node_ids"]], dtype=bool)
    np.save(out_dir / "node_allowed_for_combination.npy", allowed)

    # 划分：索引与真实时间边界都记下来，便于人工核对。
    ts = art["timestamps"]
    split_payload = split.to_dict()
    split_payload["mode"] = art.get("split_mode", "fractional")
    if split_payload["mode"] == "day_aligned":
        split_payload["steps_per_day"] = int(art["config"]["split"]["steps_per_day"])
    split_payload["timestamps"] = {
        name: {"start": str(ts[split.get(name).start]), "end": str(ts[split.get(name).stop - 1])}
        for name in SPLIT_NAMES
    }
    write_json(out_dir / "split.json", split_payload)

    stats_payload = {
        "scaler": scaler,
        "missing_by_split": missing_summary(art["values_raw"], art["valid_mask"], split),
        "per_node": per_node_stats(art["values_raw"], art["valid_mask"]),
    }
    if "intel_lab_extremes" in art:
        stats_payload["extreme_temperature"] = art["intel_lab_extremes"]
    write_json(out_dir / "stats.json", stats_payload)

    graph_payload = {
        "symmetrize": art["config"]["graph"]["symmetrize"],
        "keep_self_loops": bool(art["config"]["graph"]["keep_self_loops"]),
        "isolated_node_policy": art["config"]["graph"]["isolated_node_policy"],
        "raw": art["raw_adj_summary"],
        "isolated_before_fallback": [art["node_ids"][i] for i in art["isolated_before"]],
        "fallback_weight": art["fallback_weight"],
        "fallback_edges": [edge.as_dict(art["node_ids"]) for edge in art["fallback_edges"]],
        "final": qe_graph.graph_summary(art["adj"], art["node_ids"], art["n_components"], art["component_labels"]),
        "max_fallback_distance_m": round(
            max((edge.distance_m for edge in art["fallback_edges"]), default=0.0), 2
        ),
    }
    write_json(out_dir / "graph.json", graph_payload)

    artifacts = []
    skip = {"dataset_meta.json", "validation.json"}
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name not in skip:
            artifacts.append(
                {
                    "path": path.name,
                    "size_bytes": int(path.stat().st_size),
                    "sha256": qe_io.sha256_artifact(path),
                }
            )
    meta = {
        "dataset": art["dataset"],
        "protocol_version": art["config"].get("protocol_version", "v1"),
        "split_mode": art.get("split_mode", "fractional"),
        "scaler_mode": art["scaler"].get("mode", "global"),
        "excluded_from_combination": art.get("excluded_nodes", []),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": "scripts/data_processing/02_build_dataset.py",
        "config": {k: v for k, v in art["config"].items() if not k.startswith("_")},
        "config_path": str(config_path.relative_to(Path(ROOT))) if config_path.is_relative_to(Path(ROOT)) else str(config_path),
        "config_sha256": qe_io.sha256_file_normalized(config_path),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "shape": [int(art["values"].shape[0]), int(art["values"].shape[1])],
        "node_ids": art["node_ids"],
        "valid_mask_rule": art["config"]["missing"]["rule"],
        **({"source_identity": art["source_identity"]} if "source_identity" in art else {}),
        **({"intel_lab_audit": art["intel_lab_audit"]} if "intel_lab_audit" in art else {}),
        "split": split_payload,
        "artifacts": artifacts,
    }
    write_json(out_dir / "dataset_meta.json", meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = (ROOT / args.config).resolve()
    cfg = load_config(config_path)
    cfg["_config_path"] = str(config_path)

    out_dir = ROOT / cfg["output_dir"]
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"产物目录已存在：{out_dir}；如需重建请加 --force", file=sys.stderr)
        return 1

    art = build_artifacts(cfg)
    results = validate(art)
    meta = save(art, out_dir, config_path)
    write_json(out_dir / "validation.json", {"checks": results})

    print(f"=== {art['dataset']} 预处理完成 ===")
    print(f"  输出目录  {out_dir}")
    print(f"  矩阵      {art['values'].shape[0]} 步 × {art['values'].shape[1]} 节点")
    print(f"  划分      train {art['split'].train.start}–{art['split'].train.stop - 1}，"
          f"val {art['split'].val.start}–{art['split'].val.stop - 1}，"
          f"test {art['split'].test.start}–{art['split'].test.stop - 1}")
    scaler = art["scaler"]
    if scaler.get("mode") == "hybrid":
        print(
            f"  标准化    hybrid：sigma_global={scaler['global_std']:.4f}（{scaler['global_std_mode']}），"
            f"逐节点训练均值已扣除，样本 {scaler['n_values']} 个（仅训练段有效值）"
        )
    else:
        print(
            f"  标准化    mean={scaler['mean']:.4f}, std={scaler['std']:.4f}, "
            f"样本 {scaler['n_values']} 个（仅训练段有效值）"
        )
    print(f"  图        {art['adj'].shape[0]} 节点，连通分量 {art['n_components']}，"
          f"回退补边 {len(art['fallback_edges'])} 条")
    print("  校验：")
    failed = 0
    for item in results:
        mark = "PASS" if item["status"] == "PASS" else "FAIL"
        failed += item["status"] != "PASS"
        print(f"    [{mark}] {item['check']}: {item['detail']}")
    print(f"  产物清单  {len(meta['artifacts'])} 个文件，见 dataset_meta.json")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
