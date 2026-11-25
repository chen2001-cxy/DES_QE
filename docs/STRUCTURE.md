# 项目结构（2026-11-25）

实验一已冻结，身份清单见 `experiments/exp1_dynamic_sensor_selection/MANIFEST.yaml`；实验二 METR-LA PQC V1 的 96 个候选训练 run、验证段选模、16 个评价任务和资源成本已经完成，机器汇总与结果位于 `reports/experiment2/` 和 `docs/experiment2/09-METR-LA-PQC-V1初步结果.md`。PQC 事后诊断已完成；完整 QK-0 已运行但未过预设选择质量门槛，结果见 `reports/experiment2/qk0/` 和 `docs/experiment2/14-QK-0结果审核.md`。结构条件化 PQC V2 的 A2-1R 最小实现与 smoke 已通过；下一步先冻结 A2-2 正式训练、选模、身份与资源计划，正式训练与评价仍关闭。本文件是当前结构的唯一说明，迁移过程由 Git 历史保存。

## 维护职责

- 本文件由 Codex 持续维护，并与项目根 `README.md`、`AGENTS.md` 保持一致。
- DS 如需新增顶层目录、改变目录职责、移动或合并正式文件、调整实验分层，应先向 Codex 提交结构变更说明；Codex 核验引用、哈希和实验身份影响后更新本表。
- 在既定目录职责内新增普通代码、配置、测试或结果文件，不需要逐文件审批；DS 仍需维护对应目录 README、索引和 MANIFEST，并在交付时报告变化。

## 1. 目录

```text
DES_QE/
├─ experiments/
│  ├─ exp1_dynamic_sensor_selection/   # 实验一身份
│  └─ exp2_quantum_sensor_selection/   # 实验二 METR-LA PQC V1 试点身份
├─ configs/                            # 实验一配置；experiment2/ 含 PQC V1 候选配置
├─ scripts/
│  ├─ data_processing/                # 可复用数据核验与加工（01–02）
│  ├─ experiment1/                    # 实验一冻结入口（03–12）
│  └─ experiment2/                    # 实验二 PQC 训练/评价/诊断与量子核 QK-I1/QK-0 入口
├─ src/qe/                             # 公共实现；quantum/ 含实验二模型与训练辅助
├─ tests/                              # 当前 181 passed + 2 skipped（DS 报告）
├─ data/                               # 原始数据（不入库）
├─ data_processed/                     # 三数据集底座 + 实验一轨迹 + 实验二固定组合索引
├─ runs/experiment2/                   # 实验二 96 个候选训练 run、checkpoint 与资源定标
├─ reports/                            # 实验一结果/缓存；experiment2/ 含训练身份、16 个评价结果与机器汇总
├─ docs/
│  ├─ experiment1/                     # 实验一入口：索引、协议、报告、results、audits
│  ├─ experiment2/                     # 实验二索引、协议、缓存审计、实现与资源检查
│  ├─ exploration/                     # 未冻结探索；个人材料已移出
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
3. **结果层**：实验一 `reports/` 与 `data_processed/*/runs/` 的冻结产物不搬动、不改名；实验二使用独立的 `data_processed/experiment2/`、`runs/experiment2/`、`reports/experiment2/`。
4. **文档层**：`docs/experiment1/`、`docs/experiment2/` 分别是两个实验的入口；历史阶段材料由 Git 追溯。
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
- 结果使用 `reports/expN/`、`data_processed/expN/`、`deliverables/expN/`；
- 配置进入 `configs/expN/`，不再继续平铺；
- 未正式启动的方向放 `docs/exploration/`，不污染冻结实验链路；
- 实验二当前已建立身份、索引、协议、缓存审计、量子依赖、兼容性测试、模型接口、配置候选、训练/评价入口、固定组合索引与资源检查；METR-LA 的 96 个候选训练 run、验证段选模、16 个评价结果、资源成本、PQC 诊断和初步报告已生成。量子核 QK-I1、QK-I2 与完整 QK-0 产物位于 `src/qe/quantum/`、`scripts/experiment2/16_run_qk0_full.py`、`data_processed/experiment2/metr_la/qk0/`、`reports/experiment2/qk0/` 及 `docs/experiment2/12-QK-I1最小实现与smoke.md`、`docs/experiment2/14-QK-0结果审核.md`；QK-0 未过门槛，QK-1 不启动。结构条件化 PQC V2 的 A2-0 协议与 A2-1R smoke 文档位于 `docs/experiment2/15-A2-0结构条件化PQC-V2协议与接口审计.md`、`docs/experiment2/16-A2-1最小实现与smoke.md`；A2-1R 已通过，正式训练前须先冻结 A2-2 计划。
