# data/processed/metr_la_v2/ 产物说明

本目录由 `qes/scripts/data_processing/02_build_dataset.py` 生成，采用 METR-LA v2 数据协议（自然日 83/12/24 天、
混合标准化、缺失/掉线处理、统一图）。**不要手工改里面的文件**；要改协议就改
`qes/configs/metr_la_v2.yaml`，在新实验身份下重新生成；现有冻结产物保持不动。

`dataset_meta.json` 是产物清单：记录下面每个文件的 sha256 与字节数，`04`/`05` 运行前会逐文件校验。

## 一、主流程真正读的文件

| 文件 | 格式 | 大小 | 内容 | 谁读 |
| --- | --- | --- | --- | --- |
| `dataset.npz` | npz | ~32 MB | `values`(T×N 标准化, 缺失 0)、`values_raw`(原始 km/h, 缺失 NaN)、`valid_mask`(bool)、`timestamps`、`node_ids` | `qe.data.load_dataset`，所有下游 |
| `laplacian_norm.npy` | float64 (207,207) | 168 KB | 对称归一化拉普拉斯 `I − D^{-1/2} W D^{-1/2}` | 重建器 |
| `split.json` | JSON | <1 KB | 训练/验证/测试的 `slice` 边界、`n_steps`、`ratios` | `load_dataset` 重建 `TimeSplit` |
| `stats.json` | JSON | 45 KB | 标准化参数 `scaler`（逐节点均值 + 全局标准差）、缺失统计、逐节点统计 | `load_dataset`、文档 |
| `dataset_meta.json` | JSON | 7 KB | 数据集名、环境指纹、14 项校验结果、**每个产物的 sha256 与字节数** | 哈希链、`04`/`05` 校验 |

## 二、图的不同形态（为什么不止一张）

图的处理链是：原始邻接 → 对称化(max) → 去自环 → 给孤立节点补弱边 → 归一化/拉普拉斯。
不同步骤的图都保留，是为了消融和审计。

| 文件 | 格式 | 内容 | 用途 |
| --- | --- | --- | --- |
| `adj.npy` | float64 (207,207) | **统一图**：对称、含自环、孤立节点已补边 | 主流程默认图 |
| `adj_noloop.npy` | float64 (207,207) | 统一图去自环 | 拉普拉斯计算 |
| `adj_sym_noloop.npy` | float64 (207,207) | **补弱边之前**的图（仅对称化 + 去自环） | 对比"补边是否影响结果"的消融 |
| `adj_rw.npy` | float64 (207,207) | 行归一化图 | 备用（图网络类方法） |
| `edge_index.npy` | int32 (2,E) | 边表，含自环 | 备用（图模型输入） |
| `node_is_isolated.npy` | bool (207,) | 补边前哪些节点是孤立的（本数据为 717804） | 审计 |
| `node_allowed_for_combination.npy` | bool (207,) | 是否允许进入组合效用候选池（717804 为 False） | `05` 组合分析 |
| `graph.json` | JSON | 图统计：边数、连通分量、度分布、补边记录 | 文档与核验 |

## 三、校验报告

| 文件 | 内容 |
| --- | --- |
| `validation.json` | `02` 的 14 项校验逐条结果（时间递增、拉普拉斯半正定、边表一致等） |

## 四、怎么重建

```powershell
python qes/scripts/data_processing/02_build_dataset.py --config qes/configs/metr_la_v2.yaml --force
```

该命令会覆盖指定输出，仅用于明确批准的复现。需要 `data/original/` 下的原始 h5 与图文件（见仓库根目录 `data/README.md`）。本 README 不是产物，
不被 `dataset_meta.json` 记录，也不会被 `02` 覆盖。
