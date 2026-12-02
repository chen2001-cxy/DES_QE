# 实验二复现入口（METR-LA 闭环）

> 状态：PQC V1、QK-0 与 A2 已完成；A2 L1 未通过，不进入 L2。  
> 不要求重跑；以下命令用于身份核验和已冻结结果复现。

当前 GitHub `main` 包含 METR-LA 的加工输入（`data/processed/metr_la_v2/`）、实验二固定索引、冻结预测和运行身份。核对现有结果无需下载原始 `metr-la.h5`；原始文件的获取与校验见仓库根 [README](../../README.md#数据与环境)。

## 当前可执行

```powershell
# QK-I2 dry-run（不写文件）
python qes/scripts/experiment2/16_run_qk0_full.py --dry-run

# A2 L1 身份审计（只读，不重跑评价）
python qes/scripts/experiment2/22_a2_identity_audit.py

# C0 协议 dry-run（不训练 OOF）
python qes/scripts/experiment2/23_c0_residual.py --dry-run

# C0 归档校验（只读；核对历史代码 blob、fold 身份与产物哈希）
python qes/scripts/experiment2/25_c0_archive_verify.py
```

> C0 的 `validate_fold` 会用**当前** `23_c0_residual.py` 的字节哈希校验 fold；迁移给脚本加了仓库根引导后字节变化，因此它按设计拒绝用旧 fold 接续新代码。归档本身的完整性由上面的 `25_c0_archive_verify.py` 核对（历史 blob `a1994a8:scripts/experiment2/23_c0_residual.py` 与 fold 记录一致）。

PQC V1 冻结选模与评价汇总直接见 `reports/experiment2/selection_manifest.json` 和 `reports/experiment2/evaluation_summary.json`。`02_train_pqc_v1.py --build-index-only`、`12_evaluate_manifest.py`、`05_aggregate_eval.py` 与 QK smoke 会生成或改写产物，重新执行时须在独立副本中确认目标路径。

A2 正式训练与 L1 已执行一次；正式结果在：

```text
runs/experiment2/a2/full_58a16e872d554b84/
reports/experiment2/a2/l1_eval/
```

完整 QK-0 已执行一次，正式结果在：

```text
reports/experiment2/qk0/full_7218b9724911ffde/
```

不要为了“复现”直接重跑完整 QK-0；正式目录已存在，脚本会拒绝覆盖。

## 已执行流程

1. 96 次 PQC 候选训练；
2. `04_select_manifest.py` 生成验证选模清单；
3. 16 个选中 checkpoint 评价；
4. `05_aggregate_eval.py` 生成 PQC 汇总；
5. 完整 QK-0：512/256/128、9 个验证上下文、五种核、验证段选 λ；
6. QK-0 gate 未通过，QK-1 不启动；
7. A2：48-run 正式训练、验证选模、L1 评价；L1 未通过。

## 身份

- 缓存：`reports/09_set_cache_full_088cac8d.npz`
- 组合索引：`data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz`
- QK-0 索引：`data_processed/experiment2/metr_la/qk0/qk0_index_seed2026.npz`
- PQC 配置：`configs/experiment2/pqc_v1.yaml`
- QK-0 配置：`configs/experiment2/qk0.yaml`
- PQC 结果：`reports/experiment2/<run_id>/`
- QK-0 结果：`reports/experiment2/qk0/full_7218b9724911ffde/`
- A2 正式清单：`runs/experiment2/a2/full_58a16e872d554b84/selection_manifest.json`
- A2 L1 结果：`reports/experiment2/a2/l1_eval/summary.json`
- A2 身份审计：`reports/experiment2/a2/l1_eval/identity_audit.json`
- C0 协议：`docs/experiment2/25-C0残差诊断协议.md`
- C0 dry-run：`reports/experiment2/c0/dry_run.json`
- 身份清单：`experiments/exp2_quantum_sensor_selection/MANIFEST.yaml`

不覆盖实验一产物，不把 QK-0 验证段筛选写成正式任务优势；不重跑 A2 L1，不进入 L2。
