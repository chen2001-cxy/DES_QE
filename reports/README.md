# reports/ 目录说明

结果由脚本重新生成；当前仓库只保留说明，结果文件在完整运行 `02–06` 后产生。

| 文件 | 生成脚本 | 说明 |
| --- | --- | --- |
| `01_data_check_metr-la.json` | `01_check_data.py` | 原始数据只读核验 |
| `01_data_check_pems-bay.json` | `01_check_data.py` | 仅核验，不进入主流程 |
| `04_baselines_summary.{json,csv}` | `04_run_baselines.py` | 四档 × 10 种子 × 4 方法 |
| `06_bootstrap_stats_full_<run_id>.json` | `06_bootstrap_stats.py` | 日块 Bootstrap + Holm（版本化） |
| `05_combination_utility_*.json` | `05_combination_utility.py` | 组合效用（smoke / full） |
| `07_high_order_full_*.json` / `.npz` | `07_high_order_analysis.py` | 三阶交互与 07b 的父产物 |
| `07b_derived_*.json` | `07b_derive_stats.py` | 从 07 缓存派生统计 |
| `08_shared_history_*.json` | `08_shared_history.py` | 共享历史小实验 |
| `09_set_cache_full_*.npz` | `09_build_set_cache.py` | 方案 C 集合效用缓存（float64） |
| `10_sets_c2_*.json` | `10_train_sets.py` | 方案 C 修正后训练与选择指标 |
| `10_sets_c2_prefix_*.json` | （git 恢复） | 修正前记录，仅作对照 |
| `10b` | `10b_ridge_recompute.py` | 更新写回 `10_sets_c2_*.json`：二阶系数、逐日/配对汇总 |

不再有 `archive/` 目录与消融分支结果；所有方法按问题定义登记。
