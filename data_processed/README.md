# data_processed/ 目录说明

| 目录 | 状态 | 是否随仓库发布 | 内容 |
| --- | --- | --- |
| `metr_la_v2/` | **当前主线** | ✅ 是 | `dataset.npz`、图、划分、统计、14 项校验、`runs/` |
| `metr_la/` | 历史（v1） | ❌ 否 | 精确 70/10/20 + 全局标准化，仅作对照 |
| `metr_la_v2/runs/recon_fit/` | 当前（params + climatology） | ✅ 是 | `params.json`（200 组网格 + 指纹）、`climatology.npy`、`history/` 旧参数归档 |
| `metr_la_v2/runs/baselines/<run_id>/` | 仅主线 `full_06eab3e7_1230a740_cbb8527f` | ✅ 是 | 每个 run_id 一套 52 个 `.npz` + 52 个 `.json`；主线 `full_06eab3e7_1230a740_cbb8527f` |

## 产物清单

`metr_la_v2/` 里 14 个文件各自是什么、谁在读、哪些是消融/审计用，见
[`metr_la_v2/README.md`](metr_la_v2/README.md)。

## 仓库内容说明

- 仓库携带 `metr_la_v2/` 的数组与元数据（约 32 MB）与主线运行目录（约 12 MB），
  装好环境后可直接跑 `04`（重跑会覆盖）、`06`（直接读现成结果）、`05 --smoke`；
- v1 对照、旧参数归档、旧运行目录与 `raw` 消融轨迹不随仓库发布；
- 无原始 `data/*.h5` 时，`01`/`02`/`03` 需要自行下载 METR-LA 后再跑；
- 因 v1 对照不随仓库发布，`pytest` 在干净克隆里为 52 passed + 2 skipped。

## 约定

- 每个 `run_id` 由 `{full|partial_bXX|分支}_{data8}_{config8}_{params8}` 组成，相同输入得到相同目录；
- 旧运行目录保留为历史分支，不删除；其与主线的关系见 `docs/09-状态台账.md`；
- `dataset_meta.json` 记录全部产物的 sha256，`04`/`05` 运行前会逐文件校验。
