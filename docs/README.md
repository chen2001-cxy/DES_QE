# 文档目录与索引

本目录保存项目文档，并明确每部分包含哪些文件。

## 目录约定

1. **products** —— 实验过程中产生的中间文档、实验协议、数据冻结参数等（多为 `.md`）。
   1. `experiment1`、`experiment2` 等文件夹保存对应实验必要的中间文件、协议与结果，实验执行完成后更新。
   2. `exploration` 对应探索阶段的内容；可按阶段或时间段在其中新建文件夹。
   3. `temp` 非探索阶段的试验记录，参照 `experiment1` 的命名方式保存中间文档、协议与冻结参数；确认完成或冻结后把必要文件转入正式实验目录，其余标注为历史。
   4. `process` 对应数据处理相关的文档；后续若采用新处理方法，可在其中新建文件夹。
2. **delivery** —— 实验结束后整理的结果文档与正式材料（多为 Word、Excel）。
   1. `experiment1`、`experiment2` 等保存对应实验的结果与文档。
   2. `stage1`、`stage2` 等保存对应阶段的结果与文档，当前阶段由用户确定。
3. **recurrence** —— 复现各实验结果所需的内容（身份、MANIFEST、REPRODUCE）。
4. **records** —— 跨实验的项目级记录：数据核验、预处理与交接、分叉决策、状态台账。
5. 各文件夹内部不必要时不新增 `README.md`，简单说明写在本文件里即可。

## 文档索引

当前入口：[实验一索引](products/experiment1/00-实验一索引.md)、[实验二索引](products/experiment2/00-实验二索引.md)、[第三阶段问题定义草案](products/experiment3/01-问题定义-草案.md)。实验身份与复现材料在 `recurrence/`，正式交付在 `delivery/`，跨实验记录在 `records/`。实验一已冻结，实验二四条路线已按各自协议收口；第三阶段处于探索期，尚无正式协议。

### 冻结版与取用

第一阶段完整状态固定在 tag **`stage1-frozen`**（提交 `3681440`）。该 tag 与后续实验材料严格分开。

| 项 | 值 |
| --- | --- |
| tag | `stage1-frozen` |
| 提交 | `3681440` |
| 数据 / 配置 / 参数 | `06eab3e7…` / `f0603f42…` / `cd5bfabf…` |
| 主线运行 | `full_06eab3e7_f0603f42_cd5bfabf` |
| 测试 | 72 passed + 2 skipped（统一环境 `des_qe_ds`） |

取回方式（任选其一，需要网络）：

```powershell
git clone git@github.com:chen2001-cxy/qes.git
cd qes
git checkout stage1-frozen
```

也可以直接下载该 tag 的压缩包：`https://github.com/chen2001-cxy/qes/archive/refs/tags/stage1-frozen.zip`。

当前布局的校验命令（在仓库根目录执行）：`python qes/tools/check_project.py` 与 `python -m pytest -q -p no:cacheprovider`；冻结身份可用 `qe.registry.verify_config_hash` 与 `verify_data_fingerprint` 复核。

### 项目记录：records/

| 文件 | 用途 |
| --- | --- |
| [01-数据核验报告](records/01-数据核验报告.md) | 原始数据与图核验 |
| [02-预处理与交接说明](records/02-预处理与交接说明.md) | 数据协议与接口，阅读时注意 v1/v2 的历史区分 |
| [03-分叉决策登记表](records/03-分叉决策登记表.md) | 方法选择的依据与回滚记录 |
| [09-状态台账](records/09-状态台账.md) | 检查点、哈希与变更历史；历史状态不等于当前结论 |
| [STRUCTURE](STRUCTURE.md) | 当前目录职责与旧路径映射 |

### 实验一：products/experiment1/

实验一已冻结（tag `experiment1-complete-2026-11-17`）。身份清单见 `recurrence/exp1_dynamic_sensor_selection/MANIFEST.yaml`；历史版本由 Git 追溯。

| 文档 | 用途 |
| --- | --- |
| [实验一索引](products/experiment1/00-实验一索引.md) | 入口、范围与文件清单 |
| [协议](products/experiment1/01-实验协议与评价口径.md) | 数据、选择策略与评价口径 |
| [三数据集整体报告](products/experiment1/02-三数据集整体实验报告.md) | 完整技术报告 |
| [三数据集结果摘要](products/experiment1/03-实验一三数据集结果摘要.md) | 一页式结果与跨数据集判断 |
| [PEMS-BAY 结果](products/experiment1/results/PEMS-BAY结果.md) | 高阶与集合学习 |
| [Intel Lab 结果](products/experiment1/results/IntelLab结果.md) | 基础选择、高阶与集合学习 |
| [日块 Bootstrap 勘误](products/experiment1/audits/日块Bootstrap勘误.md) | 旧统计修正 |
| [α=0 可加性核验](products/experiment1/audits/alpha0可加性核验.md) | 检查点 D |

### 实验二：products/experiment2/

PQC V1、QK-0、A2、C0 均未取得相对强经典对照的稳定收益，已按各自协议收口；QK-1 与 L2 未启动。

| 文档 | 用途 |
| --- | --- |
| [实验二索引](products/experiment2/00-实验二索引.md) | 当前结果、归档入口与阅读顺序 |
| [实验二协议候选](products/experiment2/01-实验二协议_草稿.md) | PQC V1 训练/评价/留出/阈值/输出身份候选 |
| [METR-LA PQC V1 初步结果](products/experiment2/09-METR-LA-PQC-V1初步结果.md) | 16 个评价、主比较与 CNOT 消融；未达阈值 |
| [PQC V1 诊断与量子核接口审计](products/experiment2/10-PQC-V1诊断与量子核接口审计.md) | CNOT 差异来源、失败拆解与核接口 |
| [完整 QK-0 结果审核](products/experiment2/14-QK-0结果审核.md) | 完整运行、gate 未通过；未启动 QK-1 |
| [A2-2 正式训练与验证选模结果](products/experiment2/21-A2-2正式训练与验证选模结果.md) | 48-run 正式训练完成；C*=M6 |
| [A2-2 L1 局部选择评价结果](products/experiment2/22-A2-2-L1评价结果.md) | 评价段已运行；L1 未通过，不进入 L2 |
| [A2-2 身份审计](products/experiment2/23-A2-2身份审计.md) | 只读核验 checkpoint、预测和清单哈希 |
| [第二阶段综合说明](products/experiment2/24-第二阶段综合说明.md) | 汇总 PQC V1、诊断、QK-0、A2、路线 C 与跨路线结论 |
| [C0 残差诊断协议](products/experiment2/25-C0残差诊断协议.md) | 路线 C 的冻结底座、三折 OOF、六维特征与诊断接口 |
| [C0 OOF 基础预测结果](products/experiment2/26-C0-OOF基础预测结果.md) | 3 seeds × 3 folds OOF 完成 |
| [C0 经典残差探针结果](products/experiment2/27-C0经典残差探针结果.md) | Ridge/MLP 探针完成；C0 gate 未通过 |

<details>
<summary>实验二归档过程文档（archive/，16 份）</summary>

- 02-实验一集合缓存接口审计.md
- 03-PennyLane依赖确认.md
- 04-PennyLane兼容性检查.md
- 05-PQC-V1最小实现.md
- 06-PQC-V1训练链与资源检查.md
- 07-服务器运行预检.md
- 08-本机正式运行准备.md
- 11-量子核QK-0协议_草稿.md
- 12-QK-I1最小实现与smoke.md
- 13-QK-I2完整QK0运行链.md
- 15-A2-0结构条件化PQC-V2协议与接口审计.md
- 16-A2-1最小实现与smoke.md
- 17-A2-2正式训练与选模计划.md
- 18-A2-2计划预检报告.md
- 19-A2-2训练链短程预检.md
- 20-A2-2完整执行器短程验收.md

</details>

### 第三阶段与探索：products/experiment3/、products/exploration/

| 文档 | 用途 |
| --- | --- |
| [第三阶段问题定义草案](products/experiment3/01-问题定义-草案.md) | 主动动态感知的问题边界与候选动作 |
| [探索区说明](products/exploration/README.md) | 探索材料的使用边界 |
| [等价选点降成本](products/exploration/等价选点降成本_草稿_2026-11-16.md) | E 系列草稿，不属实验一 |
| [动态决策瓶颈诊断](products/exploration/动态决策瓶颈诊断_2026-11-29.md) | METR-LA 动态选择质量、成本与复用空间；只读分析 |
| [动态决策质量缺口诊断](products/exploration/动态决策质量缺口诊断_2026-11-29.md) | 动态 Greedy 相对静态/Top-K/Random 的失败片段与状态识别 |

### 身份与复现：recurrence/

| 文件 | 用途 |
| --- | --- |
| [实验一复现说明](recurrence/exp1_dynamic_sensor_selection/REPRODUCE.md) | 实验一从干净仓库复现与核验 |
| [实验二复现说明](recurrence/exp2_quantum_sensor_selection/REPRODUCE.md) | 实验二冻结输入、评价与核验 |
| [实验一身份 README](recurrence/exp1_dynamic_sensor_selection/README.md) | 实验一身份摘要 |
| [实验二身份 README](recurrence/exp2_quantum_sensor_selection/README.md) | 实验二身份摘要 |

### 正式交付：delivery/

| 清单 | 内容 |
| --- | --- |
| [实验一交付清单](delivery/experiment1/MANIFEST.md) | 实验一 Word/PDF 报告与哈希 |
| [第一阶段交付清单](delivery/stage1/MANIFEST.md) | 第一阶段整体报告 Word/PDF |

### 其他入口

- [原始数据说明](../data/README.md)（METR-LA、PEMS-BAY、Intel Lab 与传感器图）
- [脚本分组与运行顺序](../qes/scripts/README.md)
- [机器可读结果与缓存](../qes/results_middle/reports/README.md)
- [配置分类](../qes/configs/README.md)

正文中反引号包围的 `configs/...`、`reports/...`、`data_processed/...` 等旧路径以冻结记录为准，由 `qe.paths` 映射到当前 `qes/configs/`、`qes/results_middle/reports/`、`data/processed/`；可点击链接按所在文件解析。台账中的历史文件名仅用于溯源，不代表当前文件仍然存在。
