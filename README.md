# DES_QE

资源约束下的动态主动感知：每个时刻只选 K 个传感器观测，用统一的冻结重建器恢复全网状态，
比较不同选择策略。第一阶段（经典最小闭环）已完成：交付物在 `deliverables/stage1/`（DOCX + PDF），
文档从 `docs/00-索引.md` 进入，结果汇总见 `docs/24-结果整合（供复核）.md`。

## 1. 环境

```
conda create -n des_qe python=3.14 -y
conda activate des_qe
pip install -r requirements.txt        # numpy / pandas / h5py / scipy / PyYAML / pytest
```

不激活时可用 `conda run -n des_qe python ...` 代替 `python ...`。

## 2. 数据

**仓库已自带处理后的 METR-LA v2 数据**（`data_processed/metr_la_v2/`，约 32 MB）
与主线运行结果（`runs/baselines/full_06eab3e7_f0603f42_cd5bfabf/`，约 12 MB），
装好环境即可直接跑第 3 节的"直接运行"。

若要**从原始数据重建**（`01`→`03`），把 METR-LA 原始文件放到：

```
data/
├─ metr-la.h5
├─ pems-bay.h5
└─ sensor_graph/{adj_mx.pkl, graph_sensor_locations.csv, graph_sensor_ids.txt}
```

原始 h5 不随仓库发布；没有它时只能做重建以外的步骤。

## 3. 快速开始

### 直接运行（仓库已带数据，推荐）

```powershell
$env:PYTHONIOENCODING = 'utf-8'

python scripts/06_bootstrap_stats.py          # 读现成主线结果，<1 s
python scripts/05_combination_utility.py --smoke
python -m pytest -q -p no:cacheprovider       # 56 passed + 2 skipped（v1 对照不随仓库发布）
```

### 从原始数据重建（需要 `data/` 中的 h5）

```powershell
python scripts/01_check_data.py --dataset metr-la
python scripts/02_build_dataset.py --config configs/metr_la_v2.yaml
python scripts/03_fit_reconstructor.py        # ~17 min
python scripts/04_run_baselines.py            # ~7 min
```


可选：`python scripts/05_combination_utility.py --smoke`。

## 4. 目录

| 路径 | 内容 |
| --- | --- |
| `configs/` | 数据协议 / 实验配置 / 分析参数（见 `configs/README.md`） |
| `src/qe/` | 库代码：io、graph、splits、recon、select、metrics、registry |
| `scripts/` | 实验主链 01–06 |
| `tools/` | 辅助工具（Markdown → Word 转换） |
| `tests/` | 58 个测试 |
| `docs/` | 索引、协议、结果、报告与阅读路线 |
| `reports/` | 结果 JSON/CSV；`reports/archive/` 为作废/被替代结果 |
| `deliverables/stage1/` | 第一阶段正式交付物：报告 DOCX + PDF + MANIFEST |
| `data/`、`data_processed/` | 原始数据与产物（不入库，见 `.gitignore`） |

## 5. 文档

- 索引：`docs/00-索引.md`
- 数据协议：`docs/02-预处理与交接说明.md`
- 决策登记：`docs/03-分叉决策登记表.md`
- 状态台账：`docs/09-状态台账.md`
- 正式报告：`deliverables/stage1/第一阶段实验报告.docx`

## 6. 常见问题

| 现象 | 处理 |
| --- | --- |
| `TypeError: a bytes-like object is required` | 不要用 `pandas.read_hdf`，`src/qe/io.py` 已直读 HDF5 |
| `04` 报配置哈希不一致 | 改过 `experiment_la_v2.yaml`，重跑 `03` |
| `04` 报缺少 `--branch` | 覆盖 `greedy_variability` 时必须给分支名 |
| 中文乱码 | `$env:PYTHONIOENCODING='utf-8'` |
| `--force` 被拒 | 产物已存在，确认后加 `--force` |

## 7. 上传

只提交代码、配置、文档与小型结果；原始数据与产物不入库。结构与清单见 `AGENTS.md` 第 8 节。
