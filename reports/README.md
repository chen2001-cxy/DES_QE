# 结果与缓存索引

本目录保存机器可读产物；面向阅读的报告源码在 [docs/stage1](../docs/stage1/29-第一阶段整体实验报告.md)，Word/PDF 在 [交付目录](../deliverables/stage1/MANIFEST.md)。

文件名及位置保持不变：脚本通过固定路径、文件名前缀和哈希关联结果。已有结果可直接阅读，整理目录不需要重跑。

## 数据核验

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `01_data_check_metr-la.json` | 01 | 主数据核验 |
| `01_data_check_pems-bay.json` | 01 | 备用数据核验，不进入当前主实验 |

## 全网基线与统计

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `04_baselines_summary.json` / `.csv` | 04 | 四档预算下方法汇总；每档 Random 有 10 个种子，其余方法各一条 |
| `06_bootstrap_stats_full_*.json` | 06 | 配对日块 Bootstrap 与 Holm 校正 |

逐步轨迹位于 `data_processed/metr_la_v2/runs/baselines/`，冻结参数位于同级 `recon_fit/`。

## A/B 与共享历史分析

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `07_high_order_full_*.json` / `.npz` | 07 | 分析摘要与逐样本缓存，配对保留 |
| `07b_derived_*.json` | 07b | 从 07 缓存派生统计 |
| `08_shared_history_full_*_o3_*.json` | 08 | 共同历史下的当步集合效用 |

## 方案 C 与池内对照

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `09_set_cache_full_*.npz` | 09 | 特征、标签、集合掩码及上下文缓存 |
| `10_sets_c2_*.json` | 10 / 10b | 模型结果、权重、二阶重算及汇总身份 |
| `11_pool_baselines.json` | 11 | 池内规则方法与学习模型的同口径比较 |

## 保存规则

- JSON/CSV/NPZ 按来源命名；不要手工改数字、重命名冻结文件或拆散配对产物。
- 新试验先选独立输出路径；覆盖需明确授权并保留父产物身份。
- smoke、临时截图和报告排版素材不放本目录。
- 不为目录整理更改脚本默认输出；后续若需分目录输出，由 DS 单独实施并验收路径兼容性。
