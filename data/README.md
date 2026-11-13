# data/ 原始数据说明

这里放**外部下载的原始数据**，不随仓库发布（`.gitignore` 已排除 `.h5`、`.pkl`、`.csv`、`.txt`）。
第一阶段只使用 METR-LA；PEMS-BAY 仅用于只读核验，不进入任何实验。

## 目录

```text
data/
├─ metr-la.h5                             54.4 MB   METR-LA 原始速度矩阵（T×N）
├─ pems-bay.h5                           129.6 MB   PEMS-BAY（仅核验用）
├─ 数据完整性检查与后续处理建议.md          用户提供的说明文档
└─ sensor_graph/
   ├─ adj_mx.pkl                           0.17 MB  METR-LA 邻接（DCRNN 格式的 pickle）
   ├─ adj_mx_bay.pkl                       1.60 MB  PEMS-BAY 邻接
   ├─ distances_la_2012.csv                6.10 MB  METR-LA 节点间距离
   ├─ distances_bay_2017.csv               0.17 MB  PEMS-BAY 节点间距离
   ├─ graph_sensor_ids.txt                  <1 KB   节点 id 列表
   ├─ graph_sensor_locations.csv          0.01 MB  METR-LA 节点经纬度
   └─ graph_sensor_locations_bay.csv      0.01 MB  PEMS-BAY 节点经纬度
```

## 数据从哪来

DCRNN / Graph WaveNet 等公开仓库使用的同一份 METR-LA（Los Angeles County 环路检测器），
常见来源：

- DCRNN 仓库的 Google Drive 链接（`metr-la.h5` 与 `sensor_graph/`）；
- Zenodo 上的 METR-LA 镜像（搜索 "METR-LA traffic dataset"）。

下载后按上面的目录放好即可，文件名必须一致，否则 `01`/`02` 会报找不到。

## 两条约定

1. **0 是缺失哨兵**，不是真实速度 0。`metr-la.h5` 里缺失位置写 0；
   `scripts/01_check_data.py` 与 `02_build_dataset.py` 用 `isfinite & != 0` 判定有效。
2. **不要用 `pandas.read_hdf`** 读这两个 h5：它们是 pandas 0.15 时代写出的固定格式，
   现代 pandas 会抛 `TypeError`。项目里用 `src/qe/io.py` 直接读 HDF5 的
   `axis0 / axis1 / block0_values`。

## 与处理后产物的关系

```text
data/ 原始 h5 + sensor_graph
   └─ 02_build_dataset.py → data_processed/metr_la_v2/（见该目录 README）
```

只想复现实验、不想重新生成数据时，可以直接使用仓库自带的 `data_processed/metr_la_v2/`，
不需要这里的 h5；只有跑 `01`/`02`/`03` 时才需要。
