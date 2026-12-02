# 文档目录

本目录保存项目文档。[总索引](00-索引.md)列出各阶段入口，[结构说明](STRUCTURE.md)记录目录职责和新旧路径映射。根目录的 `01-数据核验报告.md`、`02-预处理与交接说明.md`、`03-分叉决策登记表.md` 和 `09-状态台账.md` 提供跨实验记录。

| 目录 | 职责 | 当前内容 |
| --- | --- | --- |
| [`products/`](products/) | 实验过程中形成的协议、诊断与结果文档，以 Markdown 为主 | `experiment1/`、`experiment2/`、`experiment3/`、`exploration/`；`process/`、`temp/` 当前为空 |
| [`recurrence/`](recurrence/) | 实验身份、清单及复现命令 | 实验一、实验二各自的 MANIFEST 与 REPRODUCE |
| [`delivery/`](delivery/) | 实验或阶段完成后的正式交付 | `experiment1/`、`stage1/` |

`products/experimentN/` 保存对应实验的必要过程、协议和结果；`exploration/` 保存阶段或时段探索材料。`temp/` 供非探索阶段的临时实验记录，确认实验完成或冻结后再按实际归属整理，并标明历史材料。`process/` 用于数据处理方法和协议，新增处理方式时可在其中建立子目录。`delivery/stageN/` 对应哪个阶段由用户决定。

简单的子目录说明集中在本页；有独立复现和归档要求的目录维护自己的 README。迁移不改变冻结实验的 MANIFEST 哈希；现行文档链接单独检查。
