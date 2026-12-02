# 项目结构（本地迁移已接线，2026-12-02）

本页记录当前本地目录的职责。研究进度见[外层当前进度表](../../../当前进度表.md)，数据与文档的细分由 [data/README](../data/README.md) 和 [docs/README](README.md) 说明。DS 已完成路径、入口和链接接线；初次布局迁移已记录于提交 `22047c5`，后续 records 整理及导航调整等待提交前校验；未重跑正式实验。C0 与实验一文档的历史身份核验见下文。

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
2. **版本管理**：`.gitignore` 已覆盖 `data/original/` 与 `try/` 等排除目录；初次布局迁移已提交；本轮继续核对 records 移动、索引合并和引用更新。未来提交按整个仓库中未被排除的内容统一纳入，不逐个挑选目录内文件；暂存后仍须检查实际清单和排除项。本轮同时存在已暂存的移动/删除与未暂存的引用更新，最终提交前统一纳入并核对。
3. **C0 身份**：归档 fold 的 `identity.code_sha256` 等于提交 `a1994a8` 中 `scripts/experiment2/23_c0_residual.py` 的 SHA-256（`69cb5816…`）。当前脚本因接线变化有新哈希，`validate_fold` 继续拒绝将旧 fold 直接用于当前代码。`qes/scripts/experiment2/25_c0_archive_verify.py` 使用历史 Git blob 核对 9 个 fold 的身份和产物哈希；只读校验通过，相关长期 `xfail` 已移除。未重训 C0，也未改变归档字节。
4. **实验一清单**：`docs/recurrence/exp1_dynamic_sensor_selection/MANIFEST.yaml` 的索引与报告两条文档 SHA-256，均能在提交 `f5d63a1`（tag `experiment1-integrated-2026-11-23`）对应文件找到；它们在迁移前 HEAD 已与当前文档不同。清单原值保留，`check_project.py --verify-hashes` 现可核对历史 blob，同时对现行文档单独检查链接，命令通过；清单的较早 `frozen_ref` 不应被误解为两条后来文档的来源版本。
5. **数据溯源**：旧版 `data/README.md` 含原始数据 SHA-256 与编号核验；现行 README 说明目录职责并指向历史版本，原始文件证据保留在 Git 历史与数据核验报告中。

这次目录变更不改变实验一、二及第三阶段已有产物的研究结论和生成时身份。
