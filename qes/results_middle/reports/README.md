# reports/ 结果与缓存

实验一的**当前有效产物、哈希与用途**以 `docs/recurrence/exp1_dynamic_sensor_selection/MANIFEST.yaml` 为唯一入口；本文件只列分组。下表中文件名相对于本目录，清单中的旧 `reports/` 路径由 `qe.paths` 映射至 `qes/results_middle/reports/`。

## 实验一（current）

| 数据集 | 基础选择 | 高阶效用 | 集合学习 |
| --- | --- | --- | --- |
| METR-LA | `04_baselines_summary.*`、`06_*_bootstrap_fixed.json` | `07_high_order_full_f0603f42_*`、`07b_derived_full_*`、`08_shared_history_full_*` | `09_set_cache_full_088cac8d.npz`、`10_sets_c2_f47d2b8b.json`、`10b_metrla_ridge.json`、`11_pool_baselines.json` |
| PEMS-BAY | `04_baselines_pems_bay_summary.*`、`06_*_pems_bay_*_bootstrap_fixed.json` | `07_pemsbay_*_ff72423d.*`、`07b_derived_pemsbay_*_ff72423d_*`、`08_pemsbay_*`、`12_additivity_check_*` | `09_set_cache_pemsbay_full_*`、`10_pemsbay_sets_c2_*`、`10b_pemsbay_ridge.json`、`11_pemsbay_pool_baselines.json` |
| INTEL LAB | `04_baselines_intel_lab_summary.*`、`06_bootstrap_stats_intel_lab_bootstrap_fixed.json` | `07_intellab_*_a161dd2e.*`、`07b_derived_intellab_*_a161dd2e_*`、`08_intellab_*` | `09_set_cache_intellab_full_*`、`10_intellab_sets_c2_*`、`10b_intellab_ridge.json`、`11_intellab_pool_baselines.json` |

## 实验二（METR-LA，已闭环）

| 模块 | 主要产物 |
| --- | --- |
| PQC V1 | `experiment2/selection_manifest.json`、`experiment2/evaluation_summary.json`、`experiment2/resource_cost.json`、`experiment2/M*_*/` |
| QK-I1 smoke | `experiment2/qk0/smoke_4295a278_54940d63/` |
| 完整 QK-0 | `experiment2/qk0/full_7218b9724911ffde/`（config、index、models、predictions、summary、run_meta） |
| A2-1 smoke | `experiment2/a2/smoke_seed0/` |
| A2-2 precheck | `experiment2/a2/precheck.json` |
| A2-2 chain pilot | `experiment2/a2/chain_pilot/` |
| A2-2 full acceptance | `../runs/experiment2/a2/full_1e511b82276f44f1/` |
| A2-2 formal run | `../runs/experiment2/a2/full_58a16e872d554b84/`；`experiment2/a2/formal_run_summary.json` |
| A2-2 L1 eval | `experiment2/a2/l1_eval/`；`identity_audit.json` |
| C0 OOF 与经典探针 | `../runs/experiment2/c0/` 等冻结运行目录，以及 `experiment2/` 中的相关结果；归档身份按实验二 MANIFEST 与只读校验入口核对 |

实验二身份与哈希以 `docs/recurrence/exp2_quantum_sensor_selection/MANIFEST.yaml` 为准。C0 旧 fold 由 `qes/scripts/experiment2/25_c0_archive_verify.py` 对历史代码 blob 和产物哈希只读核验，当前代码不会直接续用旧身份。QK-0 未通过预设 gate，QK-1 未启动。

## 实验一后处理诊断

| 产物 | 用途 |
| --- | --- |
| `experiment1_dynamic_selection_timing_2026-11-29.json/.npz/.log` | 只跑选点的逐时刻计时补测；不对应正式实验一结果，供动态决策瓶颈诊断使用 |

## 实验三（问题界定阶段的参照运行）

| 产物 | 用途 |
| --- | --- |
| `experiment3/switch_night_0000-0600_<modes>_<budgets>_<data8>_<config8>_<params8>/summary.json` | 固定时段切换参照：每天 00:00–05:59 强制 Top-K / 静态 Greedy，其余时间动态 Greedy（时段固定，不含自定义窗口参数）；对照实验一冻结动态轨迹；含日程、身份哈希、逐预算指标、06:00 首小时损失、换点与累计新增节点数 |
| 同名目录下 `b<预算>_{topk,static}.npz` | 各切换轨迹的逐时刻掩码、固定分母 MAE 与有效单元数 |

当前身份为 `switch_night_0000-0600_static+topk_b10-b20-b30-b50_06eab3e7_f0603f42_cd5bfabf`（数据指纹/配置/参数与实验一主线一致）；该参照运行不是正式实验一结果，也不改变实验一冻结身份。

## 已清理

`smoke`、`partial_b10`、无 `_bootstrap_fixed` 的旧 bootstrap、PEMS 旧 float32 高阶结果、旧名 `10_sets_c2_9f714a54` 已从当前分支删除，可经 Git 历史追溯。不要手工改名或移动 current 产物。
