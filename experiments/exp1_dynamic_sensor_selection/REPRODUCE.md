# 实验一复现命令

> 这些命令仅供复现；实验一冻结后默认不得覆盖原产物。执行前先备份或使用独立输出目录。

## 基础选择

```powershell
python scripts/02_build_dataset.py --config configs/metr_la_v2.yaml
python scripts/03_fit_reconstructor.py --config configs/experiment_la_v2.yaml
python scripts/04_run_baselines.py --config configs/experiment_la_v2.yaml
python scripts/06_bootstrap_stats.py --dataset metr-la
```

PEMS-BAY / INTEL LAB 将 `--config` 换成对应配置；INTEL LAB 为 `configs/intel_lab_v1.yaml` 与 `configs/experiment_intel_lab.yaml`。

## 高阶效用

```powershell
python scripts/05_combination_utility.py --experiment configs/experiment_la_v2.yaml --combination configs/combination.yaml
python scripts/07_high_order_analysis.py --experiment configs/experiment_la_v2.yaml --combination configs/combination.yaml --high-order configs/high_order.yaml
python scripts/07b_derive_stats.py --input reports/07_high_order_full_<...>.json
python scripts/08_shared_history.py --experiment configs/experiment_la_v2.yaml --order 3
```

## 集合学习

```powershell
python scripts/09_build_set_cache.py --experiment configs/experiment_la_v2.yaml --sets-config configs/sets_c.yaml
python scripts/10_train_sets.py --dataset metr-la --experiment configs/experiment_la_v2.yaml --sets-config configs/sets_c.yaml --epochs 60 --device cuda
python scripts/10b_ridge_recompute.py --input reports/10_<...>.json --dataset metr-la --sets-config configs/sets_c.yaml
python scripts/11_pool_baselines.py --experiment configs/experiment_la_v2.yaml --sets-config configs/sets_c.yaml
```

INTEL LAB 的集合缓存只有 4 个验证日、114 上下文，划分 72/24/18；其结论只作小规模开发期观察。
