# 脚本导航

所有命令从仓库根目录执行，入口写作 `qes/scripts/...`；脚本内的仓库路径由 `qe.paths` 解析，不依赖当前工作目录。编号在所属目录内独立管理：数据处理 01–02、实验一 03–12、实验二与实验三均从 01 开始。目录已表达实验归属，编号不表示实验之间的先后依赖。

| 分组 | 入口 | 作用 |
| --- | --- | --- |
| 数据处理 | `data_processing/01_check_data.py` → `data_processing/02_build_dataset.py` | 原始核验与预处理 |
| 实验一：全网基线 | `experiment1/03_fit_reconstructor.py` → `experiment1/04_run_baselines.py` → `experiment1/06_bootstrap_stats.py` | 拟合冻结重建器、选择策略比较、统计 |
| 实验一：早期组合诊断 | `experiment1/05_combination_utility.py` | 初步组合效用，按需使用 |
| 实验一：高阶分析 | `experiment1/07_high_order_analysis.py` → `experiment1/07b_derive_stats.py` | 轨迹生成与统计分离 |
| 实验一：共享历史 | `experiment1/08_shared_history.py` | 相同历史下只改变当步集合 |
| 实验一：集合学习 | `experiment1/09_build_set_cache.py` → `experiment1/10_train_sets.py` | 集合缓存与学习模型 |
| 实验一：局部重算 | `experiment1/10b_ridge_recompute.py` | 复用神经结果，仅重算二阶及汇总 |
| 实验一：池内规则 | `experiment1/11_pool_baselines.py` | 同池、同预算下的规则策略比较 |
| 实验一：可加性核验 | `experiment1/12_additivity_check.py` | α=0 时共同历史当步效用的加性检查（检查点 D，非高阶实验） |
| 实验二：PQC smoke | `experiment2/01_pqc_smoke.py` | PQC V1 接线、前向/梯度与单步检查，不产生正式结果 |
| 实验二：训练链 | `experiment2/02_train_pqc_v1.py` | 固定组合索引、训练与资源检查；历史正式网格已执行，迁移未重训 |
| 实验二：评价 | `experiment2/03_evaluate_pqc_v1.py` | 读取冻结 run 的 checkpoint，输出逐上下文/逐日指标；历史评价已执行 |
| 实验二：选模 | `experiment2/04_select_manifest.py` | 验证段选模、M1/M2 配对、冻结 C*；历史选模已执行 |
| 实验二：汇总 | `experiment2/05_aggregate_eval.py` | 三种子、逐日配对与日块 bootstrap；历史汇总已执行 |
| 实验二：资源汇总 | `experiment2/06_resource_summary.py` | 分模型资源外推求和 |
| 实验二：网格计划 | `experiment2/07_grid_plan.py` | 生成 96 次正式计划，不执行训练 |
| 实验二：可恢复执行 | `experiment2/08_run_grid.py` | 默认 dry-run；只执行训练，不进入评价 |
| 实验二：服务器预检（可选） | `experiment2/09_server_preflight.py` | 环境、哈希、六类预检、恢复与 dry-run |
| 实验二：本机预检 | `experiment2/09_runtime_preflight.py` | 通用环境、哈希、可写性、半成品与 dry-run |
| 实验二：半成品归档 | `experiment2/10_archive_incomplete.py` | 显式移动半成品目录，不自动调用 |
| 实验二：20 epoch 耐久 | `experiment2/11_endurance_check.py` | 独立 runtime_preflight 目录，不占正式 run ID |
| 实验二：清单评价 | `experiment2/12_evaluate_manifest.py` | 只评价选模清单 16 个 checkpoint；默认 dry-run，不训练 |
| 实验二：资源成本 | `experiment2/13_resource_cost.py` | 推理计时、参数量与 M1/M2 线路规格；不训练 |
| 实验二：PQC 诊断 | `experiment2/14_pqc_diagnostics.py` | 只读 CNOT 来源、失败拆解与 QK-0 接口审计 |
| 实验二：QK-0 入口 | `experiment2/15_run_qk0.py` | 建固定索引或运行五核 smoke；默认不跑完整 QK-0 |
| 实验二：QK-I2 完整链 | `experiment2/16_run_qk0_full.py` | 默认 dry-run；完整 QK-0 已执行一次并拒绝覆盖 |
| 实验二：A2-1R smoke | `experiment2/17_a2_smoke.py` | 修复形状/图距离后 seed 0 三 epoch；不打开评价段 |
| 实验二：A2-2 计划/预检 | `experiment2/18_a2_train.py` | 48-run dry-run、M6 身份与短程 precheck；不跑完整网格 |
| 实验二：A2-2 训练链 pilot | `experiment2/19_a2_chain.py` | 逐 epoch、最佳 checkpoint、resume 与配对 pilot |
| 实验二：A2-2 完整执行器 | `experiment2/20_a2_full.py` | 48-run 可恢复执行 |
| 实验二：A2-2 L1 评价 | `experiment2/21_a2_l1_eval.py` | 冻结清单的 90 上下文评价与日块 bootstrap |
| 实验二：A2-2 身份审计 | `experiment2/22_a2_identity_audit.py` | 只读核对清理、预测和 checkpoint 哈希 |
| 实验二：C0 协议接口 | `experiment2/23_c0_residual.py` | dry-run、OOF 训练与拼接 |
| 实验二：C0 经典残差探针 | `experiment2/24_c0_probe.py` | 配对 Ridge/MLP 验证段探针与 C0 gate |
| 实验二：C0 归档校验（只读） | `experiment2/25_c0_archive_verify.py` | 核对 C0 冻结 OOF 的历史代码 blob、fold 身份与产物哈希；不训练、不改产物 |
| 实验三：固定时段切换参照 | `experiment3/01_fixed_window_switch.py` | METR-LA 每天 00:00–05:59 强制 Top-K / 静态 Greedy、其余时间动态 Greedy；连续轨迹、只读冻结产物，输出 `qes/results_middle/reports/experiment3/` |

## 实验一调用关系

- 基础选择：`data_processing/02` → `experiment1/03` → `experiment1/04` → `experiment1/06`
- 高阶效用：`experiment1/05` → `experiment1/07` → `experiment1/07b`；共同历史 `experiment1/08`
- 集合学习：`experiment1/09` → `experiment1/10` → `experiment1/10b` → `experiment1/11`

三数据集复用同一组入口，通过 `--config` / `--experiment` / `--sets-config` 参数化；实验一身份见 `docs/recurrence/exp1_dynamic_sensor_selection/`。

## 实验二

- PQC V1、QK-0、A2 与 C0 入口已按各自协议登记在上表。
- 正式入口不自动进入评价段；含 `--dry-run` 的入口优先。

## 实验三（问题界定阶段的参照运行）

- 当前只有固定时段切换参照 `experiment3/01_fixed_window_switch.py`：不新增数据协议，只读实验一冻结数据、重建器参数与动态基线轨迹。
- 该入口用于回答“单看钟点的固定切换是否已能取得凌晨收益”；运行结果在 `qes/results_middle/reports/experiment3/`，尚未形成正式实验协议或检查点。

## 说明

- 01–12 统一使用 `des_qe_ds` 环境；需要 GPU 的脚本显式加 `--device cuda`。
- 含 `--force` 的命令可能覆盖已有结果；复现前确认输出路径。
- 当前结果：[reports 索引](../results_middle/reports/README.md)。
- 配置：[configs 索引](../configs/README.md)。
