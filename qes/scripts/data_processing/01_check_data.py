"""只读数据核验：把 data/ 里的原始文件看一遍并写出 JSON 摘要。

运行：
    python scripts/data_processing/01_check_data.py
    python scripts/data_processing/01_check_data.py --dataset pems-bay

本脚本不写任何 data/ 下的文件，只读原始数据；输出写到 reports/。

阅读提示
--------
只读核验原始 HDF5 与图文件，不改数据；结果写 reports/01_data_check_*.json。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import numpy as np  # noqa: E402

from qe import checks, graph as qe_graph  # noqa: E402
from qe import datasets, io as qe_io  # noqa: E402
from qe.splits import DEFAULT_RATIOS, make_time_split, missing_summary, original_valid_mask  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DCRNN 原始数据只读核验")
    parser.add_argument("--dataset", default="metr-la", help="数据集名（metr-la / pems-bay）")
    parser.add_argument("--report-dir", default="reports", help="JSON 报告输出目录")
    parser.add_argument("--quiet", action="store_true", help="只写 JSON，不打印摘要")
    return parser.parse_args(argv)


def build_report(dataset: str) -> dict:
    spec = datasets.get_spec(dataset)
    paths = datasets.spec_paths(spec, ROOT)

    frame = qe_io.read_hdf_frame(paths["h5"], spec.hdf_key)
    adj_ids, adj = qe_io.read_adj_pkl(paths["adj_pkl"])
    locations = qe_io.read_locations(paths["locations_csv"], spec.locations_has_header)
    ids_txt_path = paths.get("ids_txt")
    ids_txt = checks.read_ids_txt(ids_txt_path) if ids_txt_path is not None else None

    valid = original_valid_mask(frame.values, spec.sentinel)
    split = make_time_split(len(frame.timestamps), DEFAULT_RATIOS)

    # 对称化后的孤立节点才是真正需要回退的节点：原始有向图里
    # "只有出边没有入边"的节点在取 max 后会获得邻居。
    sym = qe_graph.symmetrize(adj, "max")
    n_comp, labels = qe_graph.components(qe_graph.strip_self_loops(sym))

    report = {
        "dataset": dataset,
        "generated_by": "scripts/data_processing/01_check_data.py",
        "project_root": str(ROOT),
        "raw_files": {name: checks.file_fingerprint(path) for name, path in paths.items()},
        "sensor_frame": {
            "hdf_key": frame.hdf_key,
            "shape": [int(s) for s in frame.shape],
            "columns_dtype": "string",
            "values_dtype": str(frame.values.dtype),
        },
        "time_axis": checks.time_axis_summary(frame.timestamps),
        "values": checks.value_summary(frame.values, spec.sentinel),
        "valid_mask_rule": f"isfinite(x) & (x != {spec.sentinel})",
        "missing_by_split": missing_summary(frame.values, valid, split),
        "node_alignment": checks.node_alignment_summary(frame.node_ids, adj_ids, locations, ids_txt),
        "raw_adjacency": checks.adjacency_summary(adj, adj_ids),
        "symmetrized_adjacency": {
            **checks.adjacency_summary(sym, adj_ids),
            "n_components": int(n_comp),
            "component_sizes": sorted(np.bincount(labels).tolist(), reverse=True)[:10],
        },
        "split_preview": split.to_dict(),
    }
    return report


def fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def print_summary(report: dict) -> None:
    frame = report["sensor_frame"]
    time = report["time_axis"]
    values = report["values"]
    align = report["node_alignment"]
    adj = report["raw_adjacency"]
    miss = report["missing_by_split"]

    print(f"=== {report['dataset']} ===")
    print(f"  数据矩阵      {frame['shape'][0]} 步 × {frame['shape'][1]} 节点")
    print(f"  时间范围      {time['start']} → {time['end']}  ({time['span_days']} 天)")
    print(f"  采样间隔      {time['interval_mode_seconds'] // 60} 分钟，断点 {time['n_interval_changes']} 处，"
          f"重复时间戳 {time['n_duplicate_timestamps']} 个")
    print(f"  数值范围      [{values['min']}, {values['max']}]，NaN {values['n_nan']}，Inf {values['n_inf']}")
    print(f"  缺失标记      0 值占比 {fmt_pct(values['sentinel_rate'])}（{values['n_sentinel']} 个单元）")
    for part in ("train", "val", "test", "overall"):
        block = miss[part]
        print(f"  {part:<9}缺失率 {fmt_pct(block['missing_rate']):>7}  "
              f"整行全缺 {block['steps_all_missing']} 步")
    print(f"  节点对齐      HDF5 列与邻接顺序一致={align['hdf_equals_adj_order']}，"
          f"缺坐标 {len(align['locations_missing'])} 个")
    if "ids_txt_equals_hdf" in align:
        print(f"  ids.txt       与 HDF5 列集合一致={align['ids_txt_equals_hdf']}")
    print(f"  原始邻接      {adj['shape'][0]}×{adj['shape'][1]}，非零 {adj['n_nonzero']}，"
          f"对称={adj['is_symmetric']}，自环 {adj['n_self_loops']}，"
          f"零度节点 {adj['n_zero_degree_nodes']}")
    print(f"  原始孤立节点  {adj['isolated_nodes'] or '无'}")
    sym = report["symmetrized_adjacency"]
    print(f"  对称化后      对称={sym['is_symmetric']}，零度节点 {sym['n_zero_degree_nodes']}，"
          f"连通分量 {sym['n_components']}（最大 {sym['component_sizes'][0] if sym['component_sizes'] else 0} 节点）")
    print(f"  对称化后孤立  {sym['isolated_nodes'] or '无'}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(args.dataset)

    out_dir = ROOT / args.report_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"01_data_check_{args.dataset}.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    if not args.quiet:
        print_summary(report)
        print(f"\nJSON 已写入 {out_path}")

    # 只对结构性矛盾返回非零：节点集合对不上说明后续一切比较都不可信。
    align = report["node_alignment"]
    if not align["hdf_equals_adj_order"]:
        print("错误：HDF5 列顺序与邻接节点顺序不一致", file=sys.stderr)
        return 1
    if align["locations_missing"]:
        print(f"错误：{len(align['locations_missing'])} 个节点缺少坐标", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
