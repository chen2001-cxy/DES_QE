# 项目结构（2026-11-17）

实验一已冻结，身份清单见 `experiments/exp1_dynamic_sensor_selection/MANIFEST.yaml`。本文件只描述当前结构，迁移过程由 Git 历史保存。

## 1. 目录

```text
DES_QE/
├─ experiments/                 # 实验身份（每个实验一个目录）
│  └─ exp1_dynamic_sensor_selection/  # README、MANIFEST.yaml、REPRODUCE.md
├─ configs/                     # 17 个 YAML，按配置包分组说明
├─ scripts/                     # 公共流水线 01–12（三数据集参数化复用）
├─ src/qe/                      # 公共实现
├─ tests/                       # 126 个测试
├─ data/                        # 原始数据（不入库）
├─ data_processed/              # 处理后数据与运行轨迹
├─ reports/                     # 机器结果与缓存；current 由 MANIFEST 唯一定位
├─ docs/
│  ├─ experiment1/              # 当前入口：索引、协议、总报告、results、audits
│  ├─ exploration/              # 未冻结探索材料
│  ├─ stage1/  stage2/          # 历史阶段材料
│  ├─ guides/  assets/
│  └─ 00/01/02/03/09 + STRUCTURE
├─ deliverables/
│  ├─ experiment1/              # 实验一唯一正式交付（DOCX + PDF + MANIFEST）
│  └─ stage1/  stage2/          # 历史交付
└─ tools/                       # md_to_docx、check_project
```

## 2. 分层原则

1. **身份层**：`experiments/` 只放身份与复现入口，不放代码或结果。
2. **实现层**：`scripts/`、`src/qe/` 保持公共；实验通过参数复用，不为每个实验复制脚本。
3. **结果层**：`reports/`、`data_processed/` 中的 current 产物不搬动、不改名；trial/superseded 由 Git 追溯。
4. **文档层**：`docs/experiment1/` 是当前入口；`docs/stage2/` 为历史快照，状态可能过期。
5. **交付层**：`deliverables/experiment1/` 是实验一唯一正式交付；`stage1/` 保持冻结。

## 3. 新增实验

- 新实验建 `experiments/expN_<topic>/`，写 README、MANIFEST、REPRODUCE；
- 结果使用 `reports/expN/`、`data_processed/expN/`、`deliverables/expN/`；
- 配置可进入 `configs/expN/`，不再继续平铺；
- 未正式启动的方向放 `docs/exploration/`，不污染已冻结的实验链路。
