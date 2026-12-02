# 实现与运行目录

本目录保存项目代码、配置、测试与机器结果。命令从仓库根目录 `Code/qes/` 执行；路径解析集中在 `src/qe/paths.py`，旧版冻结配置和清单中的相对路径按既定映射读取，不改其内容。

| 路径 | 用途 |
| --- | --- |
| [`configs/`](configs/README.md) | 数据协议、重建与选点配置，以及实验二冻结配置 |
| `src/qe/` | 数据读取、选点、重建、指标、量子模块与归档查询等可复用实现 |
| [`scripts/`](scripts/README.md) | 按 `data_processing/`、`experiment1/`、`experiment2/`、`experiment3/` 分组的运行与只读校验入口 |
| `tests/` | 单元、身份守卫与实验接口测试；根目录 `pytest.ini` 指向此处 |
| `tools/` | 项目结构与归档身份自检等维护工具 |
| [`results_middle/`](results_middle/README.md) | 机器生成的报告、运行记录与冻结结果 |

冻结数据位于仓库根目录的 [`data/processed/`](../data/processed/README.md)，实验身份和复现命令位于 [`docs/recurrence/`](../docs/README.md)。具体入口与产物说明在对应目录的 README 中；本页只维护目录职责。
