# DES_QE / qes

动态环境感知与量子增强研究的本地代码仓库。本地目录为 `Code/qes/`；GitHub 仓库与本地 `origin` 均指向 `chen2001-cxy/qes`。

**迁移状态（2026-12-02）**：路径解析、忽略规则、复现命令和文档链接已接通。默认结构自检与 `--verify-hashes`、C0 历史归档只读校验均通过；全量测试由 DS 在临时副本中验证为 216 passed、2 skipped。实验一清单的两条文档哈希对应历史版本，现行文档继续单独检查；C0 当前脚本不会冒用旧 fold 身份。没有重训或重跑正式实验，也没有刷新冻结清单；初次布局迁移已记录于提交 `22047c5`；当前四份跨实验记录移入 `docs/records/`，原文档索引合并进 `docs/README.md`，这些调整已记录于提交 `c69fd30`。后续文件按当前目录职责维护。细节见[结构说明](docs/STRUCTURE.md)。

## 研究与既有结果

实验一在 METR-LA、PEMS-BAY、Intel Lab 上建立了经典动态选点参照，结果已冻结；身份及复现材料现位于[实验一归档](docs/recurrence/exp1_dynamic_sensor_selection/)，[三数据集报告](docs/products/experiment1/02-三数据集整体实验报告.md)与[交付清单](docs/delivery/experiment1/MANIFEST.md)仍可阅读。

实验二的 PQC V1、QK-0、A2 和 C0 已按各自协议收口，未取得相对强经典对照的局部选择收益；见[实验二归档](docs/recurrence/exp2_quantum_sensor_selection/)和[第二阶段综合说明](docs/products/experiment2/24-第二阶段综合说明.md)。第三阶段处于探索期，[问题定义草案](docs/products/experiment3/01-问题定义-草案.md)与[动态决策诊断](docs/products/exploration/README.md)仅提供探索依据；正式实验协议尚未启动。最新状态以外层[当前进度表](../../当前进度表.md)和实际 Git、产物为准。

已有实验结果的身份、数值、冻结配置和脚本哈希沿用生成时的记录；当前目录迁移不代表重新运行或重新确认实验。

## 目录导航

| 路径 | 职责 |
| --- | --- |
| [`qes/`](qes/README.md) | 具体实现：`configs/`、`src/qe/`、`scripts/`、`tests/`、`tools/` |
| [`data/`](data/README.md) | `original/` 原始输入；`processed/` 加工数据与冻结轨迹 |
| [`qes/results_middle/`](qes/results_middle/README.md) | `runs/` 与 `reports/` 机器中间产物及结果 |
| [`docs/`](docs/README.md) | `products/` 实验与探索文档；`recurrence/` 实验身份与复现材料；`delivery/` 正式交付；`records/` 跨实验核验、交接、决策与台账 |
| [`docs/STRUCTURE.md`](docs/STRUCTURE.md) | 新旧目录映射、目录职责及归档身份校验 |
| [`AGENTS.md`](AGENTS.md) | 代码协作、依赖与冻结结果约定 |
| `try/` | 用户个人尝试区，不由 agent 处理，也不纳入 Git |

## 数据与环境

三个数据集的已加工输入目前位于 `data/processed/metr_la_v2/`、`data/processed/pems_bay_v2/`、`data/processed/intel_lab_v1/`；用途见[data 目录说明](data/README.md)及[加工数据说明](data/processed/README.md)。原始交通数据和 Intel Lab 文件位于 `data/original/`，由 `.gitignore` 排除。数据来源及原文件 SHA-256 原记录仍可从 Git 历史的旧版 `data/README.md` 核对。

既有实验采用 `des_qe_ds` 环境；依赖分为 `requirements.txt`、`requirements-ds.txt`、`requirements-quantum.txt`。本轮只完成迁移接线与测试，尚未执行正式实验复现。

从[实验一 REPRODUCE](docs/recurrence/exp1_dynamic_sensor_selection/REPRODUCE.md)与[实验二 REPRODUCE](docs/recurrence/exp2_quantum_sensor_selection/REPRODUCE.md)查看新目录下的复现命令。清单中保留的旧相对路径由 `qe.paths.RepoRoot` 解析到新位置；旧哈希仍表示原始生成身份。
