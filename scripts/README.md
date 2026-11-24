# 脚本导航

所有命令从 DES_QE 项目根目录执行。目录保持原路径，按任务阅读本表即可；阶段收尾后不需要顺次重跑。

| 分组 | 入口 | 作用 |
| --- | --- | --- |
| 数据准备 | `01_check_data.py` → `02_build_dataset.py` | 原始核验与预处理 |
| 全网基线 | `03_fit_reconstructor.py` → `04_run_baselines.py` → `06_bootstrap_stats.py` | 拟合冻结重建器、选择策略比较、统计 |
| 早期组合诊断 | `05_combination_utility.py` | 初步组合效用，按需使用 |
| A/B 分析 | `07_high_order_analysis.py` → `07b_derive_stats.py` | 轨迹生成与统计分离 |
| 共享历史分析 | `08_shared_history.py` | 相同历史下只改变当步集合 |
| 方案 C | `09_build_set_cache.py` → `10_train_sets.py` | 集合缓存与学习模型 |
| C 局部重算 | `10b_ridge_recompute.py` | 复用神经结果，仅重算二阶及汇总 |
| 池内规则对照 | `11_pool_baselines.py` | 同池、同预算下的规则策略比较 |
| 可加性核验 | `12_additivity_check.py` | α=0 时共同历史当步效用的加性检查（检查点 D，非高阶实验） |
| 实验二 PQC | `experiment2/01_pqc_smoke.py` | PQC V1 6 qubit 接线、前向/梯度与单步 smoke，不产生正式结果 |

以上箭头表示依赖关系，不是要求每次全部执行。01–11 统一使用 `des_qe_ds` 环境；需要 GPU 的脚本显式加 `--device cuda`。

- 当前结果：[reports 索引](../reports/README.md)。
- 配置：[configs 索引](../configs/README.md)。
- 详细阅读：[代码阅读路线](../docs/guides/21-代码阅读路线.md)。
- 报告生成工具在 `tools/`，不属于实验链。
- 含 `--force` 的命令可能覆盖已有结果；复现前确认输出路径。
- 目录整理未改变任何 Python 文件、默认路径或代码哈希。
- G 系列新增：`02` 在 `dataset: intel_lab` 时走 `src/qe/intel_lab.py` 的文本 gzip 解析与 C′ 构建（空字段保留、`122.153` 删除、5 分钟中位数、官方 connectivity）。
- 第二阶段新增：`02` 支持 `split.mode: explicit_dates`（按日期边界，用于 PEMS-BAY）；`03` 支持 `--grid-limit N`（试跑）与 `reconstructor.tuning_metric`（PEMS-BAY 用 `network_fixed_mae`）；`04` 默认拒绝试跑参数（`--allow-trial-params` 放行并标记）、在非 METR-LA 数据集上输出带数据集名的结果文件，并拆分 selection/recon/metrics/save 计时；`06` 支持 `--dataset pems-bay`（37 天、独立输出、跨预算共享日期、12 比较合并 Holm），**默认输出名带 `_bootstrap_fixed` 后缀**，无该后缀的旧文件仅作溯源。

- 第二阶段 PEMS 扩展：`07/08/09/10/10b/11` 支持 `--experiment` / `--combination` / `--high-order` / `--sets-config`；`09` 按时间戳选前 12 个完整自然日并记录剔除上下文；`11` 读取数据集自身冻结的 α/β 并校验配置、参数与数据指纹；PEMS 产物统一带数据集标签，不与 LA 混名。

## 实验一调用关系

- 基础选择：`02 → 03 → 04 → 06`
- 高阶效用：`05 → 07 → 07b`，共同历史 `08`
- 集合学习：`09 → 10 → 10b → 11`

三数据集复用同一组入口，通过 `--config` / `--experiment` / `--sets-config` 参数化；实验一身份见 `experiments/exp1_dynamic_sensor_selection/`。
