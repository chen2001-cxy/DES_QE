# 实验一精确复现命令

## 从 GitHub 当前 `main` 接续

当前 `main` 已包含 METR-LA、PEMS-BAY、Intel Lab 的正式加工输入（`data/processed/`）、冻结重建器参数和主线选择轨迹。克隆后可直接读取数据、运行测试或复核已有结果；从加工数据重新计算后续步骤时，各数据集按下文从 `03_fit_reconstructor.py` 开始，跳过 `02_build_dataset.py`。实验二也复用这些已加工输入。

下文的 `--force` 命令会覆盖对应产物，应在独立副本中运行。若要验证**从原始观测到加工数据**的全链路，才需按仓库根 [README](../../README.md#数据与环境) 获取原始文件并执行 `02_build_dataset.py`。下方历史标签用于还原当时的实验身份；当前 `main` 才包含本次补齐的三套加工数据与主线轨迹。

> **标签选择**：
> - `experiment1-complete-2026-11-17` —— 只覆盖 11-17 的结果数据（复跑数值用这个）；
> - `experiment1-integrated-2026-11-23` —— 覆盖整合后的完整结构（含 11-18 结果报告、11-22 通俗导读、PEMS 参数文件）。**要完整还原当前结构，用这个。**
>
> **不要在主工作区覆盖冻结产物**；以下步骤全部在隔离 worktree 中执行。

## 0. 隔离副本

```powershell
git worktree add ..\DES_QE-exp1 experiment1-integrated-2026-11-23
cd ..\DES_QE-exp1
```

把原始数据按当前布局放入（或建立只读链接）：`data/original/metr-la.h5`、`data/original/pems-bay.h5`、`data/original/sensor_graph/`、`data/original/intel_lab/`；`data/processed/` 由 `02` 重新生成。

## 1. METR-LA

```powershell
python qes/scripts/data_processing/02_build_dataset.py --config configs/metr_la_v2.yaml --force
python qes/scripts/experiment1/03_fit_reconstructor.py --config configs/experiment_la_v2.yaml --force
python qes/scripts/experiment1/04_run_baselines.py --config configs/experiment_la_v2.yaml --force
python qes/scripts/experiment1/06_bootstrap_stats.py --dataset metr-la --force

python qes/scripts/experiment1/05_combination_utility.py --experiment configs/experiment_la_v2.yaml --combination configs/combination.yaml --force
python qes/scripts/experiment1/07_high_order_analysis.py --experiment configs/experiment_la_v2.yaml --combination configs/combination.yaml --high-order configs/high_order.yaml --force
python qes/scripts/experiment1/07b_derive_stats.py --input reports/07_high_order_full_f0603f42_cd5bfabf.json --force
python qes/scripts/experiment1/08_shared_history.py --experiment configs/experiment_la_v2.yaml --order 3 --force

python qes/scripts/experiment1/09_build_set_cache.py --experiment configs/experiment_la_v2.yaml --sets-config configs/sets_c.yaml --force
python qes/scripts/experiment1/10_train_sets.py --dataset metr-la --experiment configs/experiment_la_v2.yaml --sets-config configs/sets_c.yaml --epochs 60 --device cuda --force
python qes/scripts/experiment1/10b_ridge_recompute.py --input reports/10_sets_c2_f47d2b8b.json --dataset metr-la --sets-config configs/sets_c.yaml --out reports/10b_metrla_ridge.json --force
python qes/scripts/experiment1/11_pool_baselines.py --experiment configs/experiment_la_v2.yaml --sets-config configs/sets_c.yaml --out reports/11_pool_baselines.json
```

## 2. PEMS-BAY

```powershell
python qes/scripts/data_processing/02_build_dataset.py --config configs/pems_bay_v2.yaml --force
python qes/scripts/experiment1/03_fit_reconstructor.py --config configs/experiment_bay_v2.yaml --force
python qes/scripts/experiment1/04_run_baselines.py --config configs/experiment_bay_v2.yaml --force
python qes/scripts/experiment1/06_bootstrap_stats.py --dataset pems-bay --force

python qes/scripts/experiment1/05_combination_utility.py --experiment configs/experiment_bay_v2.yaml --combination configs/combination_bay_v2.yaml --force
python qes/scripts/experiment1/07_high_order_analysis.py --experiment configs/experiment_bay_v2.yaml --combination configs/combination_bay_v2.yaml --high-order configs/high_order_bay_v2.yaml --force
python qes/scripts/experiment1/07b_derive_stats.py --input reports/07_pemsbay_high_order_full_29e7bee1_38e3786e_20fd5d04_a3d02d45_ff72423d.json --force
python qes/scripts/experiment1/08_shared_history.py --experiment configs/experiment_bay_v2.yaml --order 3 --timesteps 12 --history-seed 2030 --force
python qes/scripts/experiment1/12_additivity_check.py --experiment configs/experiment_bay_v2.yaml --force

python qes/scripts/experiment1/09_build_set_cache.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml --force
python qes/scripts/experiment1/10_train_sets.py --dataset pems-bay --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml --epochs 60 --device cuda --force
python qes/scripts/experiment1/10b_ridge_recompute.py --input reports/10_pemsbay_sets_c2_9f714a54.json --dataset pems-bay --sets-config configs/sets_bay_v2.yaml --out reports/10b_pemsbay_ridge.json --force
python qes/scripts/experiment1/11_pool_baselines.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml --out reports/11_pemsbay_pool_baselines.json
```

## 3. INTEL LAB

```powershell
python qes/scripts/data_processing/02_build_dataset.py --config configs/intel_lab_v1.yaml --force
python qes/scripts/experiment1/03_fit_reconstructor.py --config configs/experiment_intel_lab.yaml --force
python qes/scripts/experiment1/04_run_baselines.py --config configs/experiment_intel_lab.yaml --force
python qes/scripts/experiment1/06_bootstrap_stats.py --dataset intel-lab --force

python qes/scripts/experiment1/05_combination_utility.py --experiment configs/experiment_intel_lab.yaml --combination configs/combination_intel_v1.yaml --force
python qes/scripts/experiment1/07_high_order_analysis.py --experiment configs/experiment_intel_lab.yaml --combination configs/combination_intel_v1.yaml --high-order configs/high_order_intel_v1.yaml --force
python qes/scripts/experiment1/07b_derive_stats.py --input reports/07_intellab_high_order_full_85473c3c_8e26f676_9064dc72_e7ab70af_a161dd2e.json --force
python qes/scripts/experiment1/08_shared_history.py --experiment configs/experiment_intel_lab.yaml --order 3 --timesteps 12 --history-seed 2030 --force

python qes/scripts/experiment1/09_build_set_cache.py --experiment configs/experiment_intel_lab.yaml --sets-config configs/sets_intel_v1.yaml --force
python qes/scripts/experiment1/10_train_sets.py --dataset intel-lab --experiment configs/experiment_intel_lab.yaml --sets-config configs/sets_intel_v1.yaml --epochs 60 --device cuda --force
python qes/scripts/experiment1/10b_ridge_recompute.py --input reports/10_intellab_sets_c2_c3ae93e1.json --dataset intel-lab --sets-config configs/sets_intel_v1.yaml --out reports/10b_intellab_ridge.json --force
python qes/scripts/experiment1/11_pool_baselines.py --experiment configs/experiment_intel_lab.yaml --sets-config configs/sets_intel_v1.yaml --cache reports/09_set_cache_intellab_full_aa4903a0_e7ab70af.npz --results reports/10_intellab_sets_c2_c3ae93e1.json --out reports/11_intellab_pool_baselines.json
```

## 4. 对照

用 `MANIFEST.yaml` 中的 `sha256` 对照关键产物；数值对照允许浮点末位差异，结构、形状与划分必须逐项一致。复现完成后删除 worktree：`git worktree remove ..\DES_QE-exp1`。
