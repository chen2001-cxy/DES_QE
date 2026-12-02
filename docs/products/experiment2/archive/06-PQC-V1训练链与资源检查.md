# PQC V1 训练链与资源检查

> 状态：训练链已实现；只运行了 M1 的 3 epoch 资源检查，未运行完整网格、未运行评价段效果比较。

## 1. 新增文件

| 文件 | 作用 |
| --- | --- |
| `configs/experiment2/pqc_v1.yaml` | V1 候选配置：留出、模型、训练、调参、阈值、输出路径 |
| `data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz` | 固定未见组合索引 |
| `scripts/experiment2/02_train_pqc_v1.py` | 组合索引、单模型训练、checkpoint、资源检查 |
| `scripts/experiment2/03_evaluate_pqc_v1.py` | 读取冻结 checkpoint，输出逐上下文/逐日评价指标 |
| `scripts/experiment2/04_select_manifest.py` | 验证段选模、M1/M2 配对、冻结 C*，输出带哈希 manifest |
| `scripts/experiment2/05_aggregate_eval.py` | 跨模型三种子、逐日配对和日块 bootstrap 汇总 |
| `scripts/experiment2/06_resource_summary.py` | 分模型资源外推求和 |
| `scripts/experiment2/07_grid_plan.py` | 生成 96 次正式网格计划，不执行训练 |
| `scripts/experiment2/08_run_grid.py` | 可恢复执行网格；默认 dry-run，不进入评价段 |
| `src/qe/quantum/experiment.py` | 数据接口、同阶候选域、遗憾、索引与 run_id |
| `src/qe/quantum/train.py` | 模型构造、训练、岭回归、评价辅助 |

## 2. 固定组合索引

```text
data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz
SHA-256 C9A70603123D6AE9E4335C19C680C25020148A18B0A018BFB96E2D0DDD6CC975
```

- 未见组合：35 个（2/9/24，按 k=1/2/3 分层）；
- 已见组合：141 个（含空集）；
- 同阶候选域：
  - k=1：10；
  - k=2：45；
  - k=3：120；
- 空集不进入固定 k 选择域；
- 训练/验证只使用已见组合。

## 3. 资源定标

各模型族分别跑 1 组配置、seed 0、3 个 epoch，batch 8 contexts；M5 跑 1 个正则值。首轮与稳定轮分开记录。

| 模型 | 首轮 s | 第 2 轮 s | 第 3 轮 s | 总计时 s | 峰值内存 MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 PQC+CNOT | 2.60 | 2.33 | 3.23 | 9.85 | 1039 |
| M2 PQC no-CNOT | 4.24 | 1.72 | 1.84 | 9.48 | 1045 |
| M3 同输入 MLP | 0.745 | 0.043 | 0.037 | 2.42 | 954 |
| M4 加性 | 0.832 | 0.148 | 0.153 | 2.78 | 1131 |
| M5 岭回归 | — | — | — | 0.148 | 760 |
| M6 Deep Sets | 2.655 | 0.194 | 0.192 | 4.73 | 1110 |

候选运行数为 96：

- M1/M2：各 6 配置 × 3 种子 = 18；
- M3/M4/M6：各 18；
- M5：6 个正则值，确定性各一次。

按稳定轮（第 2/3 轮均值）× 150 epoch × 18 次外推：

| 模型 | 外推小时 |
| --- | ---: |
| M1 | 2.08 |
| M2 | 1.33 |
| M3 | 0.03 |
| M4 | 0.11 |
| M5 | ≈0 |
| M6 | 0.14 |
| 合计 | 3.71 |

机器口径见 `runs/experiment2/resource_check/resource_summary.json`。该外推不含评价、数据加载、early stopping 提前结束和调参选模开销。

## 4. 候选身份与网格计划

- `candidate_hash` 不含模型编号和种子，只含超参数、配置、缓存、索引身份；
- `run_id` 仍由模型、`candidate_hash`、缓存哈希和种子组成；
- 同一候选的三个种子拥有同一 `candidate_hash`；
- M1/M2 在同一超参数下共享 `candidate_hash`；
- M5 使用 `deterministic` 键，不伪造种子。

`07_grid_plan.py` 生成：

```text
reports/experiment2/grid_plan.json
```

计划共 96 次：

- M1/M2/M3/M4/M6 各 18；
- M5 6；
- 已校验候选、种子、运行目录无重复、无遗漏。

选模入口 `04_select_manifest.py` 只读取与当前配置/缓存/索引一致的运行，校验 checkpoint 哈希，要求 M1–M6 完整；M2 使用 M1 配置但记录 M2 自己的验证指标；并列时先比验证 MAE，再比固定候选哈希。

汇总入口 `05_aggregate_eval.py` 同时生成 `vs M3` 与 `vs C*` 两套配对结果，并报告每个种子的原值、均值/标准差。

## 5. 训练链检查

新增测试覆盖：

- 未见组合不进入训练/验证；
- 标准化只用训练段已见组合；
- k=1/2/3 的候选域为 10/45/120；
- 预测并列时固定索引优先；
- checkpoint 保存/恢复后前向一致；
- run_id 含模型编号与种子。

执行：

```text
tests/experiment2: 24 passed
```

## 6. 未做

- 未运行完整网格；
- 未运行评价段，避免在预算确认前产生效果结果；
- 未运行六类模型的正式比较；
- 未生成 `reports/experiment2/` 效果结果；
- 未修改实验一缓存或结果。

下一步：用户确认总时间预算后，再决定是否运行完整网格；否则先缩小网格或只运行单模型主轮。
