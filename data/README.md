# 数据目录

本目录区分外部原始输入与项目加工数据。数据处理文档预留在 `docs/products/process/`，该目录当前为空；既有数据的处理协议与校验记录可从 [`qes/configs/`](../qes/configs/README.md)、[`docs/records/01-数据核验报告.md`](../docs/records/01-数据核验报告.md)和各实验复现说明查阅。

| 目录 | 内容 | Git 范围 |
| --- | --- | --- |
| `original/` | METR-LA、PEMS-BAY 原始数据和图文件，Intel Lab 原始文件 | 外部输入，已忽略，不上传 |
| [`processed/metr_la_v2/`](processed/metr_la_v2/) | METR-LA 当前共享加工数据、图与既有冻结轨迹 | 正式产物入库，按清单核验 |
| `processed/pems_bay_v2/` | PEMS-BAY 当前共享加工数据、图与既有冻结轨迹 | 同上 |
| `processed/intel_lab_v1/` | Intel Lab 当前共享加工数据、图与既有冻结轨迹 | 同上 |
| `processed/experiment2/` | 实验二固定组合和 QK-0 索引；后续实验专用加工数据按实验建目录 | 正式索引入库 |

共享数据集按数据集命名，不归某一实验独占。各目录中的 `dataset.npz`、图文件、`split.json`、`stats.json`、`validation.json` 与 `dataset_meta.json` 分别保存加工数值、图、划分、统计、校验结果及哈希记录；具体文件以实际目录及[加工数据说明](processed/README.md)为准。`runs/` 是已有实验引用的冻结参数和轨迹，不因整理目录而覆盖。

简单的文件说明集中在本页及 `processed/README.md`；只有确有独立协议说明时才在子目录维护 README。旧版原始数据来源及 SHA-256 可从 Git 历史中的本文件追溯。

## 原始输入核对

下列三份本地原始文件的 SHA-256 已与迁移前记录逐一核对；它们只用于本地复现，不上传 GitHub。

| 文件（位于 `original/`） | 字节 | SHA-256 |
| --- | ---: | --- |
| `metr-la.h5` | 57,038,056 | `64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05` |
| `pems-bay.h5` | 135,930,936 | `65d69fb0a2323dba9867179eb7af47c8b814186bc459ff0a4937d21614153c8f` |
| `intel_lab/data.txt.gz` | 34,422,518 | `d99288c8f406ca6604d359ceaa0d8adfffa79e7095061a1e27dc4399f48c7225` |

交通图、Intel Lab 其余原始文件的指纹、来源和节点编号核对记录保存在历史版本：`git show experiment1-integrated-2026-11-23:data/README.md`。当前加工数据的哈希以各目录 `dataset_meta.json` 和实验归档清单为准。
