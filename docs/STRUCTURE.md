# 项目结构（2026-11-29）

本文件定义仓库目录职责。研究目标、阶段路线、运行状态和换会话操作见[当前进度表](../../../当前进度表.md)。

外层目录保存阶段交付、研究计划、参考文献和个人材料。`11.16-11.30/相关文档/` 保存问题定义及阶段报告，`11.16-11.30/实验结果/` 用 `00` 总览串联结果，`01`、`02` 分别保存实验一与实验二的结果 Markdown 和 Word。正式代码与机器实验产物置于 `Code/DES_QE`。实验一冻结材料从[实验一索引](experiment1/00-实验一索引.md)进入，实验二配置、协议与结果从[实验二索引](experiment2/00-实验二索引.md)进入。

## 维护职责

- 本文件由 Codex 持续维护，并与项目根 `README.md`、`AGENTS.md` 保持一致。
- DS 如需新增顶层目录、改变目录职责、移动或合并正式文件、调整实验分层，应先向 Codex 提交结构变更说明；Codex 核验引用、哈希和实验身份影响后更新本表。
- 在既定目录职责内新增普通代码、配置、测试或结果文件，不需要逐文件审批；DS 仍需维护对应目录 README、索引和 MANIFEST，并在交付时报告变化。

## 1. 目录

```text
DES_QE/
├─ experiments/
│  ├─ exp1_dynamic_sensor_selection/   # 实验一身份
│  └─ exp2_quantum_sensor_selection/   # 实验二身份与复现入口
├─ configs/                            # 共享配置；experiment2/ 含 V1、QK-0、A2 与 C0
├─ scripts/
│  ├─ data_processing/                # 可复用数据核验与加工（01–02）
│  ├─ experiment1/                    # 实验一冻结入口（03–12）
│  ├─ experiment2/                    # V1、QK-0、A2、C0 的训练、评价与诊断入口
│  └─ experiment3/                    # 第三阶段探索性参照入口
├─ src/qe/                             # 公共实现；quantum/ 含实验二模型与训练辅助
├─ tests/                              # 经典与量子实验回归测试
├─ data/                               # 原始数据（不入库）
├─ data_processed/                     # 三数据集底座 + 实验一轨迹 + 实验二固定组合索引
├─ runs/experiment2/                   # 候选训练、checkpoint、资源定标、A2 与 C0 的运行身份
├─ reports/                            # 实验一结果和冻结缓存
│  ├─ experiment2/                     # 实验二评价与诊断汇总
│  └─ experiment3/                     # 第三阶段探索性参照产物
├─ docs/
│  ├─ experiment1/                     # 实验一入口：索引、协议、报告、results、audits
│  ├─ experiment2/                     # 实验二索引、协议、缓存审计、实现与资源检查
│  ├─ experiment3/                     # 第三阶段问题定义与相关文档
│  ├─ exploration/                     # 未冻结探索与动态决策只读诊断；个人材料已移出
│  ├─ stage1/                          # 第一阶段材料
│  ├─ guides/                          # 20/21 阅读指南，22 环境与复现
│  ├─ assets/
│  └─ 00/01/02/03/09 + STRUCTURE
├─ deliverables/
│  ├─ experiment1/                     # 完整技术报告 + 精简结果报告 + MANIFEST
│  └─ stage1/                          # 第一阶段交付
├─ tools/                              # md_to_docx、check_project
├─ requirements.txt                    # 经典核心依赖
├─ requirements-ds.txt                 # 经典核心 + PyTorch
├─ requirements-quantum.txt            # 上述依赖 + PennyLane
└─ tmp/                                # 临时目录，不提交
```

## 2. 分层原则

1. **身份层**：`experiments/` 只放身份与复现入口，不放代码或结果。
2. **实现层**：`scripts/data_processing/` 放可跨实验复用的01–02数据检查与加工入口；`scripts/experiment1/` 保留实验一冻结的03–12运行与分析入口；`scripts/experiment2/`及后续实验在各自目录内从01开始。实验之间共享接口但独立回答研究问题，编号不表达前后依赖。`src/qe/` 继续放公共实现，不为每个实验复制已有模块。
3. **结果层**：实验一 `reports/` 与 `data_processed/*/runs/` 的冻结产物不搬动、不改名；实验二使用独立的 `data_processed/experiment2/`、`runs/experiment2/`、`reports/experiment2/`。第三阶段当前的固定时段切换参照放在 `reports/experiment3/`，参照产出仅供报告和讨论，不进入策略开发。
4. **文档层**：`docs/experiment1/`、`docs/experiment2/` 分别是两个实验的入口；`docs/experiment3/` 放[第三阶段问题定义草案](experiment3/01-问题定义-草案.md)及相关材料。第三阶段当前属于问题界定，正式实验身份留待协议确定。历史阶段材料由 Git 追溯。
5. **交付层**：实验一 `deliverables/experiment1/` 中，11-17 是完整技术报告，11-18 是精简结果报告，二者角色不同；不再使用“唯一正式报告”。

## 3. 三个共享数据集

`data_processed/metr_la_v2/`、`pems_bay_v2/`、`intel_lab_v1/` 是项目级 `DATASET`，可被多个实验复用：

- 数据集文件与 `runs/recon_fit/` 是共享底座；
- `runs/baselines/` 是实验一运行轨迹，暂不迁移；
- 不同数据集不共享重建器参数、候选池或证据规模；
- 实验二复用时保留原身份与划分。

## 4. 实验一个人材料

`实验一通俗导读_2026-11-22.md` 及 assets 已移至外层 `notebook/实验一通俗导读/`，不属于正式交付。PennyLane 学习路线及 assets 已移至外层 `test_code/`。

## 5. 新增实验

- 新实验建 `experiments/expN_<topic>/`，写 README、MANIFEST、REPRODUCE；
- 沿现有实验编号使用 `runs/experimentN/`、`reports/experimentN/`、`data_processed/experimentN/` 与 `deliverables/experimentN/`，按产物用途建立实际需要的目录；
- 配置进入 `configs/experimentN/`；
- 未正式启动的方向放 `docs/exploration/`，不污染冻结实验链路；
- A2 的训练子链和正式编排入口分别为 `scripts/experiment2/19_a2_chain.py`、`20_a2_full.py`，配置为 `configs/experiment2/a2_formal.yaml`。单轮验收保存在 `runs/experiment2/a2/full_1e511b82276f44f1/`；正式训练身份为 `runs/experiment2/a2/full_58a16e872d554b84/`，对应[正式训练与选模结果](experiment2/21-A2-2正式训练与验证选模结果.md)。L1 入口为 `scripts/experiment2/21_a2_l1_eval.py`，机器结果在 `reports/experiment2/a2/l1_eval/`，对应[L1 评价结果](experiment2/22-A2-2-L1评价结果.md)。A2 未过 L1，不建立 L2 产物目录。
- C0 的配置在 `configs/experiment2/c0_residual.yaml`，入口为 `scripts/experiment2/23_c0_residual.py`；OOF 身份在 `runs/experiment2/c0/oof/`，探针模型在 `runs/experiment2/c0/probe/`，结果在 `reports/experiment2/c0/`。C0 gate 未通过，量子残差未训练。
- 第二阶段问题定义、阶段报告及其 Word 位于外层 `11.16-11.30/相关文档/`；实验一与实验二的分实验结果位于外层 `11.16-11.30/实验结果/`。`docs/experiment2/24-第二阶段综合说明.md` 是项目内研究总览。04/05 修订版 Word 与现有 PDF 尚待同步核验，交付状态以外层当前进度表为准。
