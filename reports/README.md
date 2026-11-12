# reports/ 目录说明

| 文件 | 状态 | 生成脚本 |
| --- | --- | --- |
| `01_data_check_metr-la.json` | 当前 | `01_check_data.py` |
| `01_data_check_pems-bay.json` | 当前（未进入主流程） | `01_check_data.py` |
| `04_baselines_summary.{json,csv}` | **当前主线** | `04_run_baselines.py` |
| `04_baselines_rawablation_summary.{json,csv}` | 当前（探索性消融） | `04 --greedy-variability raw --branch rawablation` |
| `04b_greedy_variability_ab.json` | 当前（验证段 A/B） | `04b_greedy_variability_ab.py` |
| `05_combination_utility_smoke_*.json` | 当前（链路验证） | `05 --smoke` |
| `06_bootstrap_stats_full_<run_id>.json` | **当前** | `06_bootstrap_stats.py` |

## archive/

**不得作为当前结论引用**，只用于追溯：

| 文件 | 原因 |
| --- | --- |
| `05_combination_utility_legacy.json` | 旧协议 `_solve` + 全历史先验，信息泄漏 |
| `05_combination_utility_full_1230a740_cbb8527f.json` | 旧 `scattered` 池定义，第二阶段重跑替换 |
| `06_bootstrap_stats_superseded_pvalue.json` | 旧 p 值实现，已被中心化检验取代 |
