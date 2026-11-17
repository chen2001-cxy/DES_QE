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

## 第二阶段（PEMS-BAY，检查点 B）

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `04_baselines_pems_bay_partial_b10_summary.json` / `.csv` | 04 | **试跑**：单档 10%、4 组网格参数；只验证链路与计时，不作结论 |
| `04_baselines_pems_bay_summary.json` / `.csv` | 04 | **正式**四档汇总（52 行，`trial_params: false`） |
| `06_bootstrap_stats_pems_bay_full_*.json` | 06 | BAY 配对统计（**旧版，重采样实现有误，仅作溯源**） |
| `06_bootstrap_stats_pems_bay_full_*_bootstrap_fixed.json` | 06 | BAY 配对统计**修正版**：37 天、共享日期、每档 3 比较 + 12 比较合并 Holm |
| `06_bootstrap_stats_full_*_bootstrap_fixed.json` | 06 | 第一阶段统计的修正版（只重算统计，未重跑轨迹），见 [勘误](../docs/stage2/日块Bootstrap勘误_2026-11-16.md) |

试跑产物带 `partial_b10` 前缀、summary 里 `trial_params: true`，并记录拆分后的计时：`selection_seconds` / `recon_seconds` / `metrics_seconds` / `save_seconds`、`training_variability_seconds_by_budget`、greedy 逐时刻分布。轨迹在 `data_processed/pems_bay_v2/runs/baselines/`（该目录整体不入库）。

`06` 的默认输出名带 `_bootstrap_fixed` 后缀；**没有该后缀的 06 文件是旧统计实现的结果，只作溯源**。

## 检查点 D：可加性核验

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `12_additivity_check_alpha0_*.json` | 12 | α=0 共同历史当步效用的加性核验（残差 ~1e−16，PASS） |

## PEMS-BAY 高阶与集合学习（F-2 ~ F-5）

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `07_pemsbay_high_order_full_*_ff72423d.json/.npz` | 07 | PEMS 9 池高阶分析（**float64 缓存**，含脚本哈希；旧的无脚本后缀文件为 float32，仅溯源） |
| `07b_derived_pemsbay_*_ff72423d_*.json` | 07b | 阈值敏感性、随机遗憾相对尺度与派生统计 |
| `08_pemsbay_shared_history_full_*_o3_t12_h2030.json` | 08 | PEMS 共同历史（K=32） |
| `09_set_cache_pemsbay_full_*.npz` | 09 | PEMS 集合缓存（432 上下文 × 176 集合） |
| `10_pemsbay_sets_c2_*.json` / `10b_pemsbay_ridge.json` | 10 / 10b | PEMS 三种子训练、逐日遗憾与配对差 |
| `10b_metrla_ridge.json` | 10b | METR-LA 三种子逐日遗憾（由既有 10 结果派生，不重训） |
| `04_baselines_intel_lab_partial_b10_summary.json/.csv` | 04 | Intel Lab G-2 10% 单档 trial 冒烟汇总（不作正式结论） |
| `11_pemsbay_pool_baselines.json` | 11 | PEMS 池内规则对照（seed=0） |

## 保存规则

- JSON/CSV/NPZ 按来源命名；不要手工改数字、重命名冻结文件或拆散配对产物。
- 新试验先选独立输出路径；覆盖需明确授权并保留父产物身份。
- smoke、临时截图和报告排版素材不放本目录。
- 不为目录整理更改脚本默认输出；后续若需分目录输出，由 DS 单独实施并验收路径兼容性。

## Intel Lab（G 系列）

当前有效产物（组合配置哈希 `8e26f676`，高阶段脚本身份 `a161dd2e`）：

- `05_combination_utility_full_85473c3c_8e26f676_e7ab70af.json`：9 池、请求 200 / 每池保留 160；
- `07_intellab_high_order_full_*_a161dd2e.json/.npz` 与 `07b_derived_intellab_*_a161dd2e_94edeab7.json`；
- `08_intellab_shared_history_full_85473c3c_e7ab70af_o3_t12_h2030.json`：请求 12 / 保留 10；
- `09_set_cache_intellab_full_aa4903a0_e7ab70af.npz`（114 上下文）；
- `10_intellab_sets_c2_c3ae93e1.json`、`10b_intellab_ridge.json`、`11_intellab_pool_baselines.json`。

旧身份文件（`05` 无组合哈希、`07*_ff72423d`）已删除，可经 Git 历史追溯。`07` 产物中 `speed_low` 是历史字段名，在 Intel Lab 表示低温度水平。
