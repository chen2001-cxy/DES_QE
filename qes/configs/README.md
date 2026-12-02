# qes/configs/ 目录说明

这些 YAML 随目录迁移到 `qes/configs/`；冻结配置的文件内容未改。命令从仓库根目录执行，新命令使用 `qes/configs/...`；旧清单中的 `configs/...` 仍由路径解析器映射读取。

| 文件 | 状态 | 用途 |
| --- | --- | --- |
| `metr_la_v2.yaml` | **当前主协议** | 自然日 83/12/24、混合标准化、717804 回退与排除 |
| `experiment_la_v2.yaml` | **当前实验配置** | 重建器网格、选择方法、随机种子；其哈希进入 `params.json` |
| `pems_bay_v2.yaml` | **第二阶段数据协议** | 按日期边界 126/18/37 天、混合标准化、孤立节点保持（policy=none） |
| `experiment_bay_v2.yaml` | **第二阶段实验配置** | 与 METR-LA 相同的重建器网格与选择方法；参数独立拟合 |
| `combination.yaml` | **当前分析配置** | 组合效用参数（池规模、折数、bootstrap、τ、池种子）；**改它不影响重建器哈希** |
| `high_order.yaml` | 当前分析配置 | 方案 A/B：池、阈值、状态分位、bootstrap |
| `sets_c.yaml` | 方案 C（已归档首轮） | 集合缓存：池、时刻、历史策略、日期划分 |
| `combination_bay_v2.yaml` | **第二阶段分析配置** | PEMS 池参数：10 节点、种子 2026–2028、`exclude_nodes: []`（07 九池） |
| `high_order_bay_v2.yaml` | **第二阶段分析配置** | PEMS 高阶：200 时刻、阈值、状态分位、共同历史上下文 |
| `sets_bay_v2.yaml` | **第二阶段集合配置** | PEMS 缓存：12 个完整日期（05-07–05-18）、K=32、6/3/3 划分 |
| `intel_lab_v1.yaml` | **G 系列数据协议** | Intel Lab：C′ 23 天、5 分钟中位数、52 节点、官方 connectivity |
| `experiment_intel_lab.yaml` | **G 系列实验配置** | 与两交通数据集相同的重建器网格与选择方法；参数独立拟合 |
| `combination_intel_v1.yaml` | **G 系列组合配置** | Intel 9 池、200 时刻、ridge/folds/bootstrap |
| `high_order_intel_v1.yaml` | **G 系列高阶配置** | 阈值、状态分位、共同历史上下文 |
| `sets_intel_v1.yaml` | **G 系列集合配置** | 4 个验证日、K=5、历史 12 时刻 |
| `metr_la.yaml` | 历史（v1） | 精确 70/10/20 + 全局标准化，仅作对照 |
| `experiment_la_v1.yaml` | 历史（v1） | 旧实验配置，仅作对照 |
| `experiment2/pqc_v1.yaml` | **实验二候选冻结** | METR-LA PQC V1：留出、模型、训练、阈值与输出身份 |
| `experiment2/qk0.yaml` | 实验二量子核 | QK-0 抽样、六维输入、核、Nyström 与 gate 配置；完整 QK-0 已运行 |
| `experiment2/a2_smoke.yaml` | A2-1 smoke | 结构编码器与三头部 seed 0 三 epoch 配置 |
| `experiment2/a2_formal.yaml` | A2-2 | 正式训练、候选网格、选模与运行身份 |
| `experiment2/c0_residual.yaml` | C0 协议 | 冻结 M6、三折 OOF、六维残差特征与诊断门；不训练量子残差 |

## 约定

- 数据协议改动 → 必须重跑 `02` 起全部；
- 重建器/选择配置改动 → 配置哈希变化，`03` 必须重跑（`04` 会拒绝旧参数）；
- 分析参数按任务放入 `combination.yaml`（组合效用）、`high_order.yaml`（A/B）或 `sets_c.yaml`（C）；不要为分析改动主实验配置。
- 当前目录共有 **22 个 YAML**：根目录 17 个、`experiment2/` 内 5 个；历史配置仅供溯源，不作为默认入口。具体名称与用途见上表。

## 配置包（实验一）

| 数据集 | 数据协议 | 重建/选择 | 高阶 | 集合学习 |
| --- | --- | --- | --- | --- |
| METR-LA | `metr_la_v2` | `experiment_la_v2` | `combination` + `high_order` | `sets_c` |
| PEMS-BAY | `pems_bay_v2` | `experiment_bay_v2` | `combination_bay_v2` + `high_order_bay_v2` | `sets_bay_v2` |
| INTEL LAB | `intel_lab_v1` | `experiment_intel_lab` | `combination_intel_v1` + `high_order_intel_v1` | `sets_intel_v1` |

未来实验的配置进入 `qes/configs/experiment2/` 同级的实验目录（如 `qes/configs/experiment3/`），不再继续平铺。
