"""数据集登记表。

把"原始文件在哪里、HDF5 里用哪个 key、哨兵缺失值是什么"集中在一处，
脚本与配置只引用数据集名，避免路径散落多处。

阅读提示
--------
- 只描述"数据集有哪些文件、在哪"，不做任何计算；路径解析统一走这里。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import paths as qe_paths


@dataclass(frozen=True)
class DatasetSpec:
    """一个 DCRNN 格式数据集的原始文件描述。"""

    name: str
    h5: str
    hdf_key: str
    adj_pkl: str
    locations_csv: str
    locations_has_header: bool
    ids_txt: str | None = None
    sentinel: float = 0.0
    notes: str = ""


# key 与 DES_QE/data/sensor_graph 中的实际文件一一对应。
REGISTRY: dict[str, DatasetSpec] = {
    "metr-la": DatasetSpec(
        name="metr-la",
        h5="data/metr-la.h5",
        hdf_key="df",
        adj_pkl="data/sensor_graph/adj_mx.pkl",
        locations_csv="data/sensor_graph/graph_sensor_locations.csv",
        locations_has_header=True,
        ids_txt="data/sensor_graph/graph_sensor_ids.txt",
        sentinel=0.0,
        notes="第一阶段主数据集；0 按 DCRNN 约定视为缺失。",
    ),
    "pems-bay": DatasetSpec(
        name="pems-bay",
        h5="data/pems-bay.h5",
        hdf_key="speed",
        adj_pkl="data/sensor_graph/adj_mx_bay.pkl",
        locations_csv="data/sensor_graph/graph_sensor_locations_bay.csv",
        locations_has_header=False,
        sentinel=0.0,
        notes="扩展数据集；2017-03-12 存在夏令时导致的 65 分钟缺口。",
    ),
}


def get_spec(name: str) -> DatasetSpec:
    """按名字取登记项，未知名字直接报错而不是静默回退。"""
    try:
        return REGISTRY[name]
    except KeyError as exc:  # pragma: no cover - 参数错误路径
        known = ", ".join(sorted(REGISTRY))
        raise KeyError(f"未知数据集 {name!r}；可选：{known}") from exc


def project_root() -> Path:
    """返回仓库根目录（实现位于 ``<root>/qes/src/qe/``）。"""
    return qe_paths.repo_root()


def spec_paths(spec: DatasetSpec, root: Path | None = None) -> dict[str, Path]:
    """把登记项里的相对路径解析成绝对路径，并检查存在性。

    登记项沿用迁移前的 ``data/...`` 写法；这里经 :mod:`qe.paths` 映射到
    ``data/original/...``，不修改登记表本身。
    """
    base = Path(root) if root is not None else project_root()
    paths = {
        "h5": qe_paths.to_current(spec.h5, base=base),
        "adj_pkl": qe_paths.to_current(spec.adj_pkl, base=base),
        "locations_csv": qe_paths.to_current(spec.locations_csv, base=base),
    }
    if spec.ids_txt is not None:
        paths["ids_txt"] = qe_paths.to_current(spec.ids_txt, base=base)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("缺少原始数据文件：" + "; ".join(missing))
    return paths
