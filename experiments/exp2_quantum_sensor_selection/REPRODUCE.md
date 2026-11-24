# 实验二复现入口（训练链候选阶段）

> 状态：训练链已实现为审核候选；正式协议/网格未冻结，不运行评价段。

## 当前可执行

```powershell
# 只校验固定组合索引，不覆盖
python scripts/experiment2/02_train_pqc_v1.py --build-index-only

# 六类模型各 3 epoch 资源定标（单个模型示例）
python scripts/experiment2/02_train_pqc_v1.py --resource-check --model M1

# 汇总分模型资源
python scripts/experiment2/06_resource_summary.py

# 接线 smoke
python scripts/experiment2/01_pqc_smoke.py --contexts 4
```

资源定标不产生效果结果。

## 正式流程（协议冻结后）

1. 运行 96 次候选训练（M1/M2/M3/M4/M6 各 18，M5 为 6）；
2. `python scripts/experiment2/04_select_manifest.py` 生成验证选模清单；
3. 只对选中的 checkpoint 运行 `03_evaluate_pqc_v1.py`；
4. 所有选定模型评价完成后运行 `05_aggregate_eval.py`，生成三种子、逐日配对和 bootstrap 汇总。

## 身份

- 缓存：`reports/09_set_cache_full_088cac8d.npz`
- 组合索引：`data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz`
- 配置：`configs/experiment2/pqc_v1.yaml`
- 正式结果：`reports/experiment2/<run_id>/`

正式协议冻结前不覆盖实验一产物，不把资源定标写入效果结果。
