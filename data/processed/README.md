# data/processed/ 目录说明

## 三个共享数据集

| 目录 | 状态 | 内容 |
| --- | --- | --- |
| `metr_la_v2/` | 当前主线 | 207 节点；`dataset.npz`、图、划分、统计、校验、`runs/` |
| `pems_bay_v2/` | 当前主线 | 325 节点；数据集、图、划分、统计、`runs/` |
| `intel_lab_v1/` | 当前主线 | 52 节点、6624 步；数据集、图、划分、统计、`runs/` |
| `experiment2/` | 已有固定索引 | 实验二组合索引与 QK-0 固定索引；候选缓存和效用标签见 `qes/results_middle/reports/` |

三个数据集都是项目级共享底座，不归实验一或实验二独占。

## 冻结重建器

`<dataset>/runs/recon_fit/` 是该数据集的冻结重建器身份：

| 数据集 | 重建器身份 |
| --- | --- |
| METR-LA | blend，α=0.05，β=0.6 |
| PEMS-BAY | blend，α=0，β=0.4 |
| Intel Lab | last_observed，α=0，β=0.4 |

实验二可以引用这些冻结身份；不得覆盖、改名或重新标记为实验二产物。

## 运行轨迹

`<dataset>/runs/baselines/` 是实验一基础选择轨迹。它与共享数据集同处 `data/processed/`，已随目录迁移，仍由实验一身份清单和复现流程引用；迁移本身不重算或覆盖轨迹。

## 实验二数据

实验二固定索引位于：

```text
data/processed/experiment2/metr_la/
```

固定组合索引与 QK-0 索引已入库。实验二的集合缓存、效用标签和身份记录保留在 `qes/results_middle/reports/` 与实验二 MANIFEST 所指路径。旧清单中的 `data_processed/`、`reports/` 由 `qe.paths.RepoRoot` 映射到新目录，不修改冻结清单。
