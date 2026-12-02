# 项目结构与后续放置约定（2026-12-02）

本页记录当前本地目录的职责。研究进度见[外层当前进度表](../../../当前进度表.md)，数据与文档的细分由 [data/README](../data/README.md) 和 [docs/README](README.md) 说明。DS 已完成路径、入口和链接接线；初次布局迁移已记录于提交 `22047c5`，records 整理与索引合并已记录于提交 `c69fd30`；未重跑正式实验。C0 与实验一文档的历史身份核验见下文。

## 当前目录

```text
Code/qes/
├─ AGENTS.md, README.md, requirements*.txt, pytest.ini
├─ data/
│  ├─ original/                  原始数据，仅本地使用
│  └─ processed/                 三数据集加工数据、冻结参数与部分轨迹
├─ qes/
│  ├─ configs/                   数据协议与实验配置
│  ├─ src/qe/                    可复用实现与量子模块
│  ├─ scripts/                   数据处理、实验一/二/三入口
│  ├─ tests/                     代码测试
│  ├─ tools/                     辅助脚本
│  └─ results_middle/
│     ├─ runs/                   训练、checkpoint 等运行产物
│     └─ reports/                机器结果、摘要与探索产物
├─ docs/
│  ├─ README.md, STRUCTURE.md       文档总入口与结构说明
│  ├─ records/                    跨实验核验、交接、决策与台账
│  ├─ products/                  实验协议、分析、探索与处理过程
│  ├─ recurrence/                实验身份、MANIFEST 与复现说明
│  └─ delivery/                  正式交付文件及清单
└─ try/                           用户个人尝试；agent 不处理，不纳入 Git
```

`docs/README.md` 管理文档分层，`data/README.md` 管理数据分层，`qes/README.md` 管理具体代码目录；各层内部文件由其负责人维护。GitHub 仓库与本地 `origin` 均为 `chen2001-cxy/qes`。

## 后续沿用方式

当前结构作为后续工作基准；新增内容按职责放置，不为每个阶段复制一套工程。仓库根 `Code/qes/` 与内部实现目录 `qes/` 是两个层级，命令统一从仓库根执行。

| 后续内容 | 位置 |
| --- | --- |
| 公共方法、数据接口、量子模块 | `qes/src/qe/` |
| 正式实验的入口与配置 | `qes/scripts/experimentN/`、`qes/configs/experimentN/` |
| 探索代码与配置 | 按需建 `qes/scripts/exploration/<主题>/`、`qes/configs/exploration/<主题>/` |
| 训练与模型产物 | `qes/results_middle/runs/experimentN/<运行身份>/` |
| 指标、缓存、诊断与轨迹 | `qes/results_middle/reports/experimentN/`；探索使用 `exploration/<主题>/` |
| 探索运行产物 | `qes/results_middle/runs/exploration/<主题>/` |
| 共享 / 实验专用加工数据 | `data/processed/<数据集>/` / `data/processed/experimentN/` |
| 可读文档、复现身份、正式交付、跨实验记录 | `docs/products/`、`docs/recurrence/`、`docs/delivery/`、`docs/records/` |

`docs/products/` 内的 `experimentN/`、`exploration/`、`temp/`、`process/` 按文档 README 分工。探索结束后按正式方案选择性复用，保留来源；探索结果不因移动目录就变成正式结果。`try/` 是用户个人尝试区，agent 探索不放入其中。

现有实验一配置、平铺结果和 `data/processed/<数据集>/runs/` 冻结轨迹保持原位。新增目录按实际需要创建；Git 不保存空目录。代码入口、数据与文档分别维护所在层 README，完整文件放置表见根 `AGENTS.md` 第 10.1 节。

## 旧路径到新路径

| 旧仓库相对路径 | 当前本地位置 | 内容 |
| --- | --- | --- |
| `configs/`、`src/`、`scripts/`、`tests/`、`tools/` | `qes/configs/`、`qes/src/`、`qes/scripts/`、`qes/tests/`、`qes/tools/` | 实现与入口 |
| `data/` | `data/original/` | 原始输入 |
| `data_processed/` | `data/processed/` | 加工数据与冻结轨迹 |
| `runs/`、`reports/` | `qes/results_middle/runs/`、`qes/results_middle/reports/` | 机器产物 |
| `experiments/` | `docs/recurrence/` | 身份与复现清单 |
| `docs/experiment*/`、`docs/exploration/` | `docs/products/experiment*/`、`docs/products/exploration/` | 实验与探索文档 |
| `deliverables/` | `docs/delivery/` | 正式交付 |
| `docs/00-索引.md` | `docs/README.md` | 索引内容合并，旧文件删除 |
| docs 根目录的 01、02、03、09 记录 | `docs/records/` 下同名文件 | 跨实验记录集中存放 |

历史产物的记录可能仍引用生成时的旧路径。这些记录表达原运行身份；迁移校验需同时核对新位置、文件字节和哈希，不应靠重跑来替代文件迁移核验。

## 接线状态与历史身份

1. **路径与入口**：`qes/src/qe/paths.py` 提供仓库根及旧相对路径到新目录的映射。脚本、配置读取、测试和结构自检已接入；现行 `qes/configs/` 的 22 个 YAML 文件保持迁移前内容。DS 报告全量测试为 216 passed、2 skipped、0 xfailed；Codex 独立验证结构自检与归档身份检查通过。尚未执行正式复现。
2. **版本管理**：`.gitignore` 已覆盖 `data/original/` 与 `try/` 等排除目录；初次布局迁移已提交；本轮继续核对 records 移动、索引合并和引用更新。未来提交按整个仓库中未被排除的内容统一纳入，不逐个挑选目录内文件；暂存后仍须检查实际清单和排除项。布局与 records 整理分别记录于 `22047c5` 和 `c69fd30`；提交和推送状态以实际 Git 为准。
3. **C0 身份**：归档 fold 的 `identity.code_sha256` 等于提交 `a1994a8` 中 `scripts/experiment2/23_c0_residual.py` 的 SHA-256（`69cb5816…`）。当前脚本因接线变化有新哈希，`validate_fold` 继续拒绝将旧 fold 直接用于当前代码。`qes/scripts/experiment2/25_c0_archive_verify.py` 使用历史 Git blob 核对 9 个 fold 的身份和产物哈希；只读校验通过，相关长期 `xfail` 已移除。未重训 C0，也未改变归档字节。
4. **实验一清单**：`docs/recurrence/exp1_dynamic_sensor_selection/MANIFEST.yaml` 的索引与报告两条文档 SHA-256，均能在提交 `f5d63a1`（tag `experiment1-integrated-2026-11-23`）对应文件找到；它们在迁移前 HEAD 已与当前文档不同。清单原值保留，`check_project.py --verify-hashes` 现可核对历史 blob，同时对现行文档单独检查链接，命令通过；清单的较早 `frozen_ref` 不应被误解为两条后来文档的来源版本。
5. **数据溯源**：旧版 `data/README.md` 含原始数据 SHA-256 与编号核验；现行 README 说明目录职责并指向历史版本，原始文件证据保留在 Git 历史与数据核验报告中。

这次目录变更不改变实验一、二及第三阶段已有产物的研究结论和生成时身份。
