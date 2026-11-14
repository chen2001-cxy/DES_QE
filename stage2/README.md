# 第二阶段尝试区（stage2/）

**用途**：在 16 号规划定稿前，试用新想法、验证接口与计时方案。这里的东西**不是**第一阶段的交付物，也**不是**第二阶段的正式实验。

## 边界（硬规则）

| 允许 | 禁止 |
| --- | --- |
| 在 `probes/` 写试用脚本 | 修改 `src/qe/`、`scripts/`、`configs/`、`tests/` |
| 只读方式调用第一阶段的数据、重建器与选择器 | 写 `data_processed/`、`reports/`、`docs/stage1/`、`deliverables/` |
| 输出写到 `out/`（已在 `.gitignore`） | 把试用输出当正式结果引用 |
| 失败与无效尝试留在 `probes/` 作记录 | 把这里的东西包装成阶段结论 |

## 归位规则

试用通过并获准进入正式流程后，按 `AGENTS.md` §10.1 归位，不留在本目录：

- 实验入口 → `scripts/`（编号先查重，如 12 起）；
- 配置 → `configs/stage2/`；
- 机器结果 → `reports/stage2/<experiment_id>/<run_id>/`；
- 文档 → `docs/stage2/`。

## 与第一阶段的区别

第一阶段的结果、哈希身份（数据 `06eab3e7…`、配置 `f0603f42…`、参数 `cd5bfabf…`）与冻结产物一律只读。这里的任何数字都带"试用"标签，不进 `docs/stage1/`，也不改写 `deliverables/`。
