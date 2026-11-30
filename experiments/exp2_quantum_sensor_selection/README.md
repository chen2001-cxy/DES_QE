# 实验二：量子传感器选择（METR-LA 量子分支闭环）

## 状态

- 当前阶段：**METR-LA 量子分支当前协议闭环；A2 L1 未通过，不进入 L2**；
- PQC V1：96 个候选 run、16 个评价和资源成本已完成；未达到候选任务收益；
- 量子核 QK-0：完整运行完成；未通过预设 gate；
- QK-1：未启动；
- A2 结构条件化 PQC：48-run 正式训练完成，验证选模 `C*=M6`；L1 未通过，不进入 L2；
- 路线 C：C0 OOF 与 Ridge/MLP 探针完成；C0 gate 未通过；量子残差未训练；
- 不再扩大线路、不重复训练、不迁移 PEMS-BAY/Intel Lab。

## 研究定位

实验二在实验一冻结的动态传感器选择任务、效用语义和评价链上，检验量子方法在三个候选模块位置的可行性：

1. **PQC 效用模型**：已完成 METR-LA V1 试点，未获得候选收益；
2. **量子核**：已完成完整 QK-0 验证段筛选，未通过 gate；
3. **QAOA**：候选路线，未启动。

A2 是本阶段最后一个已执行候选：它检验结构编码器 + 小规模量子头能否改善局部组合选择。正式训练、验证选模和 L1 已完成；L1 未通过，路线 A 停在局部选择。

三条路线共享任务和评价语义，但不共享结果主表，也不因为一条路线关闭而自动关闭另一条。

## 与实验一的关系

- 实验一已完成并冻结，提供三数据集任务、候选池构造规则、效用标签、冻结重建器和评价链；
- 实验二不修改实验一正式结果和主表；
- 实验二结果写入独立结果表，引用实验一冻结基线。

## 入口

- 问题定义：`../../../../11.16-11.30/相关文档/03-问题定义_第二阶段_草稿_2026-11-27.md`
- 实验二索引：`docs/experiment2/00-实验二索引.md`
- PQC V1 结果：`docs/experiment2/09-METR-LA-PQC-V1初步结果.md`
- PQC V1 诊断：`docs/experiment2/10-PQC-V1诊断与量子核接口审计.md`
- 量子核 QK-0 结果：`docs/experiment2/14-QK-0结果审核.md`
- A2-0 结构条件化 PQC V2 协议：`docs/experiment2/archive/15-A2-0结构条件化PQC-V2协议与接口审计.md`
- A2-1 最小实现与 smoke：`docs/experiment2/archive/16-A2-1最小实现与smoke.md`
- A2-2 正式训练与选模计划：`docs/experiment2/archive/17-A2-2正式训练与选模计划.md`
- A2-2 计划预检报告：`docs/experiment2/archive/18-A2-2计划预检报告.md`
- A2-2 训练链短程预检：`docs/experiment2/archive/19-A2-2训练链短程预检.md`
- A2-2 完整执行器短程验收：`docs/experiment2/archive/20-A2-2完整执行器短程验收.md`
- A2-2 正式训练与验证选模结果：`docs/experiment2/21-A2-2正式训练与验证选模结果.md`
- A2-2 L1 评价结果：`docs/experiment2/22-A2-2-L1评价结果.md`
- A2-2 身份审计：`docs/experiment2/23-A2-2身份审计.md`
- 第二阶段综合说明：`docs/experiment2/24-第二阶段综合说明.md`
- C0 残差诊断协议：`docs/experiment2/25-C0残差诊断协议.md`；接口 `scripts/experiment2/23_c0_residual.py`
- C0 经典残差探针：`docs/experiment2/27-C0经典残差探针结果.md`
- 配置入口：`configs/experiment2/README.md`

## 当前不做

- 不重跑 PQC V1 或 QK-0；
- 不启动 QK-1；
- 不把 CNOT 内部差异写成相对经典模型的任务收益；
- 不把 QK-0 验证段筛选写成量子核任务优势；
- 不进入 L2，不重跑 A2 L1；
- 不迁移 PEMS-BAY/Intel Lab，除非另行协议；
- 不推送。
