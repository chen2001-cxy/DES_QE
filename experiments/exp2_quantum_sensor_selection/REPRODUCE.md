# 实验二复现入口（METR-LA 闭环）

> 状态：PQC V1 与完整 QK-0 已完成；PQC V1 未达候选收益，QK-0 未过预设 gate；QK-1 未启动。  
> 不要求重跑；以下命令用于身份核验和已冻结结果复现。

## 当前可执行

```powershell
# 只校验固定组合索引，不覆盖
python scripts/experiment2/02_train_pqc_v1.py --build-index-only

# PQC V1 评价状态/汇总（已有产物）
python scripts/experiment2/12_evaluate_manifest.py
python scripts/experiment2/05_aggregate_eval.py

# QK-I1 smoke（不产生正式 QK-0 结果）
python scripts/experiment2/15_run_qk0.py --smoke

# QK-I2 dry-run（不写文件）
python scripts/experiment2/16_run_qk0_full.py --dry-run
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
6. QK-0 gate 未通过，QK-1 不启动。

## 身份

- 缓存：`reports/09_set_cache_full_088cac8d.npz`
- 组合索引：`data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz`
- QK-0 索引：`data_processed/experiment2/metr_la/qk0/qk0_index_seed2026.npz`
- PQC 配置：`configs/experiment2/pqc_v1.yaml`
- QK-0 配置：`configs/experiment2/qk0.yaml`
- PQC 结果：`reports/experiment2/<run_id>/`
- QK-0 结果：`reports/experiment2/qk0/full_7218b9724911ffde/`
- 身份清单：`experiments/exp2_quantum_sensor_selection/MANIFEST.yaml`

不覆盖实验一产物，不把 QK-0 验证段筛选写成正式任务优势。
