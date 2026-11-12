# reports/ 目录说明

结果由脚本重新生成；当前仓库只保留说明，结果文件在完整运行 `02–06` 后产生。

| 文件 | 生成脚本 | 说明 |
| --- | --- | --- |
| `01_data_check_metr-la.json` | `01_check_data.py` | 原始数据只读核验 |
| `01_data_check_pems-bay.json` | `01_check_data.py` | 仅核验，不进入主流程 |
| `04_baselines_summary.{json,csv}` | `04_run_baselines.py` | 四档 × 10 种子 × 4 方法 |
| `06_bootstrap_stats_full_<run_id>.json` | `06_bootstrap_stats.py` | 日块 Bootstrap + Holm（版本化） |

不再有 `archive/` 目录与消融分支结果；所有方法按问题定义登记。
