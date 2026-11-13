# reports/ 目录说明

当前保留的是可复核的结果文件（不含 smoke 与修正前记录）。

| 文件 | 生成脚本 | 说明 |
| --- | --- | --- |
| `01_data_check_metr-la.json` | `01_check_data.py` | 原始数据只读核验 |
| `01_data_check_pems-bay.json` | `01_check_data.py` | 仅核验，不进入主流程 |
| `04_baselines_summary.{json,csv}` | `04_run_baselines.py` | 四档 × 10 种子 × 4 方法 |
| `06_bootstrap_stats_full_<run_id>.json` | `06_bootstrap_stats.py` | 日块 Bootstrap + Holm |
| `07_high_order_full_*.json` / `.npz` | `07_high_order_analysis.py` | 三阶交互（07b 的父产物） |
| `07b_derived_*.json` | `07b_derive_stats.py` | 从 07 缓存派生统计 |
| `08_shared_history_full_*_o3_*.json` | `08_shared_history.py` | 共享历史 ≤3 阶实验 |
| `09_set_cache_full_*.npz` | `09_build_set_cache.py` | 方案 C 集合效用缓存（float64） |
| `10_sets_c2_*.json` | `10_train_sets.py` / `10b_ridge_recompute.py` | 方案 C 训练、二阶重算与汇总 |
| `11_pool_baselines.json` | `11_pool_baselines.py` | 池内规则选点与学习模型的同口径遗憾 |
