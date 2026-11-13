"""原始文件读取。

不使用 ``pandas.read_hdf``：这些文件由 pandas 0.15 时代的固定格式写出，
在当前 pandas 上会因 str/bytes 兼容问题报错。这里直接按固定格式读取，
并把 pandas 的元数据（列名、时间索引）还原成普通 numpy / DatetimeIndex。

阅读提示
--------
- 原始 h5 是 pandas 0.15 时代的固定格式，不能用 `pandas.read_hdf`；
  这里直接读 `axis0 / axis1 / block0_values`，不要改成 pandas 接口。
- 缺失在原始数据里是 0（sentinel），读入后由 splits 转成 NaN 掩码。
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


@dataclass
class SensorFrame:
    """DCRNN 速度矩阵。"""

    values: np.ndarray  # (T, N) float64
    timestamps: pd.DatetimeIndex
    node_ids: list[str]
    hdf_key: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape


def _decode(value) -> str:
    """把 HDF5/pickle 中的 bytes 或 0 维数组统一成 str。"""
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "S":
            return value.tobytes().decode("utf-8", "replace").rstrip("\x00")
        if value.size == 1:
            return _decode(value.item())
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace").rstrip("\x00")
    return str(value)


def read_hdf_frame(path: Path, key: str | None = None) -> SensorFrame:
    """读取 pandas 固定格式 HDF5 中的一张 DataFrame。

    参数
    ----
    path : HDF5 文件
    key  : 组名；None 时要求文件内恰好只有一个 frame 组
    """
    with h5py.File(path, "r") as handle:
        frame_keys = [
            name
            for name in handle.keys()
            if isinstance(handle[name], h5py.Group)
            and _decode(handle[name].attrs.get("pandas_type", "")) == "frame"
        ]
        if key is None:
            if len(frame_keys) != 1:
                raise ValueError(f"{path} 中 frame 组不唯一：{frame_keys}")
            key = frame_keys[0]
        if key not in handle:
            raise KeyError(f"{path} 中不存在组 {key!r}；现有：{list(handle.keys())}")
        group = handle[key]

        axis0 = group["axis0"][:]
        axis1 = group["axis1"][:]
        values = group["block0_values"][:]
        axis1_kind = _decode(group["axis1"].attrs.get("kind", ""))

    # 列与行的方向：shape 应等于 (len(axis1), len(axis0))；若相反则转置。
    if values.shape == (len(axis1), len(axis0)):
        pass
    elif values.shape == (len(axis0), len(axis1)):
        values = values.T
    else:
        raise ValueError(
            f"block0_values 形状 {values.shape} 与轴长度 ({len(axis1)}, {len(axis0)}) 不匹配"
        )

    node_ids = [_decode(v) for v in axis0]
    if axis1_kind.startswith("datetime"):
        timestamps = pd.DatetimeIndex(axis1.astype("datetime64[ns]"))
    else:  # pragma: no cover - 当前两个数据集都是 datetime 索引
        timestamps = pd.DatetimeIndex(pd.to_datetime(axis1, unit="ns"))

    return SensorFrame(
        values=np.asarray(values, dtype=np.float64),
        timestamps=timestamps,
        node_ids=node_ids,
        hdf_key=key,
    )


def read_adj_pkl(path: Path) -> tuple[list[str], np.ndarray]:
    """读取 DCRNN 的 (ids, id_to_index, adj) pickle，返回稠密邻接。"""
    with open(path, "rb") as handle:
        obj = pickle.load(handle, encoding="latin1")
    if not isinstance(obj, (list, tuple)) or len(obj) != 3:
        raise ValueError(f"{path} 结构异常：期望 (ids, id_to_index, adj) 三元组")
    ids, id_to_index, adj = obj
    ids = [str(i) for i in ids]

    if hasattr(adj, "toarray"):
        adj = adj.toarray()
    adj = np.asarray(adj, dtype=np.float64)
    if adj.shape != (len(ids), len(ids)):
        raise ValueError(f"邻接形状 {adj.shape} 与节点数 {len(ids)} 不一致")

    expected = {node: idx for idx, node in enumerate(ids)}
    if dict(id_to_index) != expected:
        raise ValueError("id→index 映射与 ids 顺序不一致，拒绝继续")
    return ids, adj


def read_locations(path: Path, has_header: bool) -> pd.DataFrame:
    """读取传感器坐标，统一成 sensor_id / lat / lon 三列（按文件顺序）。"""
    if has_header:
        df = pd.read_csv(path)
        df = df.rename(columns={"sensor_id": "sensor_id", "latitude": "lat", "longitude": "lon"})
        df = df[["sensor_id", "lat", "lon"]]
    else:
        df = pd.read_csv(path, header=None, names=["sensor_id", "lat", "lon"])
    df["sensor_id"] = df["sensor_id"].astype(str)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    return df


def sha256_file_normalized(path: Path) -> str:
    """按统一 CRLF 换行计算文本哈希，使同一配置在 Windows/Linux/归档解压后得到相同身份。"""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()


TEXT_SUFFIXES = {".json", ".txt", ".csv", ".yaml", ".yml", ".md"}


def sha256_artifact(path: Path) -> str:
    """文本产物按换行归一化哈希，二进制产物按原始字节；保证归档解压后身份不变。"""
    path = Path(path)
    return sha256_file_normalized(path) if path.suffix.lower() in TEXT_SUFFIXES else sha256_file(path)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """流式计算文件指纹，用于交接时的可复现记录。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
