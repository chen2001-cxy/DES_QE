# DES_QE

资源约束下的动态主动感知：每个时刻只选 K 个传感器观测，用统一的冻结重建器恢复全网状态，
比较不同选择策略。第一阶段（经典最小闭环 + 高阶互补初步分析）已完成并归档：
交付物在 `deliverables/stage1/`（DOCX + PDF），文档从 `docs/00-索引.md` 进入，
结果汇总见 `docs/24-结果整合（供复核）.md`，归档报告见 `docs/25-第一阶段补充分析报告.md`。

## 1. 环境

项目使用**两个隔离环境**：主链纯 CPU，方案 C 用 GPU。

### 主链（01–08，纯 CPU）

```powershell
conda create -n des_qe python=3.14 -y
conda activate des_qe
pip install -r requirements.txt        # numpy / pandas / h5py / scipy / PyYAML / pytest
```

不激活时可用 `conda run -n des_qe python ...` 代替 `python ...`。

### 方案 C（Deep Sets，GPU）

```powershell
conda create -n des_qe_ds python=3.14 -y
conda activate des_qe_ds
pip install -r requirements-ds.txt      # torch cu132 + 与主环境一致的 numpy/pandas
```

- 需要支持 sm_120（RTX 5060）的 torch 构建（cu132/cu128）；
- 版本与验证命令见 `AGENTS.md` §3.2；
- **两个环境不要混装**：主链结果只在 CPU 环境产生，GPU 环境只用于方案 C。

## 2. 数据

**仓库已自带处理后的 METR-LA v2 数据**（`data_processed/metr_la_v2/`，约 32 MB）
与主线运行结果（`runs/baselines/full_06eab3e7_f0603f42_cd5bfabf/`，约 12 MB），
装好环境即可直接跑第 3 节的“直接运行”。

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

python scripts/06_bootstrap_stats.py                 # 读现成主线结果，<1 s
python scripts/05_combination_utility.py --smoke     # 组合效用小规模，约 10 s
python scripts/07_high_order_analysis.py --smoke     # 高阶交互小规模，约 30 s
python scripts/07b_derive_stats.py --input reports/07_high_order_full_<...>.json
python scripts/08_shared_history.py --order 3        # 共享历史小实验，约 35 s
python -m pytest -q -p no:cacheprovider              # 66 passed + 6 skipped（含 1 个需 torch 的跳过）
```

全量补充分析：`07` 约 12 分钟（只求解抽样时刻），`08` 约 35 秒。

方案 C（需 `des_qe_ds`）：

```powershell
D:\anaconda3\envs\des_qe_ds\python.exe scripts\09_build_set_cache.py --force   # 约 40 s
D:\anaconda3\envs\des_qe_ds\python.exe scripts\10_train_sets.py --epochs 60 --force
```

### 从原始数据重建（需要 `data/` 中的 h5）

```powershell
python scripts/01_check_data.py --dataset metr-la
python scripts/02_build_dataset.py --config configs/metr_la_v2.yaml
python scripts/03_fit_reconstructor.py        # ~18 min
python scripts/04_run_baselines.py            # ~13 min
```

## 4. 目录

| 路径 | 内容 |
| --- | --- |
| `configs/` | 数据协议 / 实验配置 / 组合与高阶分析参数（见 `configs/README.md`） |
| `src/qe/` | 库代码：io、graph、splits、recon、select、metrics、combine、registry |
| `scripts/` | 主链 01–06；分析 07 / 07b / 08；方案 C 09 / 10 |
| `tools/` | 辅助工具（Markdown → Word 转换） |
| `tests/` | 72 个测试 |
| `docs/` | 当前文档 10 篇；`docs/history/` 为过程留档与已归档文档 |
| `reports/` | 当前结果 JSON/CSV（含 07/07b/08 产物） |
| `deliverables/stage1/` | 第一阶段交付物：实验报告、第一组结果、补充分析报告（DOCX + PDF）+ MANIFEST |
| `data/`、`data_processed/` | 原始数据与产物（原始 h5 不入库，见 `.gitignore`） |

## 5. 文档

- 索引：`docs/00-索引.md`
- 数据协议：`docs/02-预处理与交接说明.md`
- 决策登记：`docs/03-分叉决策登记表.md`
- 状态台账：`docs/09-状态台账.md`
- 项目导读 / 代码阅读路线：`docs/20-项目导读.md`、`docs/21-代码阅读路线.md`
- 补充分析：`docs/23-高阶互补补充分析.md`、`docs/24-结果整合（供复核）.md`
- 归档报告：`docs/25-第一阶段补充分析报告.md` 与 `deliverables/stage1/第一阶段补充分析报告.docx`
- 方案 C 首轮（C0–C2）：已归档，见 `docs/history/2026-11-13_方案C首轮归档.md`
- 方案 C 实验报告：`docs/28-方案C首轮实验报告.md` 与 `deliverables/stage1/方案C首轮实验报告.docx`
- 第一阶段整体报告：`docs/29-第一阶段整体实验报告.md` 与 `deliverables/stage1/第一阶段整体实验报告.docx`
- 正式报告：`deliverables/stage1/第一阶段实验报告.docx`

## 6. 常见问题

| 现象 | 处理 |
| --- | --- |
| `TypeError: a bytes-like object is required` | 不要用 `pandas.read_hdf`，`src/qe/io.py` 已直读 HDF5 |
| `04` 报配置哈希不一致 | 改过 `experiment_la_v2.yaml`，重跑 `03` |
| `torch.cuda.is_available()` 为 False | 检查是否装成 CPU/旧架构轮子，需 cu132/cu128 |
| 中文乱码 | `$env:PYTHONIOENCODING='utf-8'` |
| `--force` 被拒 | 产物已存在，确认后加 `--force` |

## 7. 上传

只提交代码、配置、文档与小型结果；原始数据与产物不入库。结构与清单见 `AGENTS.md` 第 8 节。
