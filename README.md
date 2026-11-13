# DES_QE

资源约束下的动态主动感知：每个时刻只选 K 个传感器观测，用统一的冻结重建器恢复全网状态，比较不同选择策略。当前阶段已收尾。

- **看阶段结果**：[第一阶段整体实验报告](docs/stage1/29-第一阶段整体实验报告.md)。
- **找正式交付文件**：[交付清单](deliverables/stage1/MANIFEST.md)（Word / PDF）。
- **找协议、分析和台账**：[文档索引](docs/00-索引.md)。
- **读代码与复现入口**：[脚本导航](scripts/README.md)；协作与运行限制见 [AGENTS.md](AGENTS.md)。
- **了解目录规范及本次迁移**：[结构说明](docs/STRUCTURE.md)。
- **DS 新增或归档文件前**：先按 [AGENTS.md](AGENTS.md) 第10节检查存放位置、命名及索引同步要求。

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

## 3. 复现命令（需要复现时使用）

阶段已收尾，日常阅读直接使用已有结果，不需执行以下命令。含 `--force` 的历史复现命令会覆盖产物，执行前应另存结果或确认覆盖范围。

### 直接运行（仓库已带数据，推荐）

```powershell
$env:PYTHONIOENCODING = 'utf-8'

python scripts/06_bootstrap_stats.py                 # 读现成主线结果，<1 s
python scripts/05_combination_utility.py --smoke     # 组合效用小规模，约 10 s
python scripts/07_high_order_analysis.py --smoke     # 高阶交互小规模，约 30 s
python scripts/07b_derive_stats.py --input reports/07_high_order_full_<...>.json
python scripts/08_shared_history.py --order 3        # 共享历史小实验，约 35 s
python -m pytest -q -p no:cacheprovider              # 66 passed + 6 skipped（主环境；GPU 环境 70 passed + 2 skipped）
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
| `src/qe/` | 数据、重建、选择、指标、交互分析与集合模型的公共模块 |
| `scripts/` | 主链 01–06；分析 07 / 07b / 08；方案 C 09 / 10 / 10b / 11 |
| `tools/` | 辅助工具：Markdown → Word（`md_to_docx.py`）、结构自检（`check_project.py`） |
| `tests/` | 72 个测试 |
| `docs/` | 根目录为协议与台账；`guides/` 为阅读指南；`stage1/` 为本阶段分析和报告源码 |
| `reports/` | 机器可读结果与 NPZ 缓存，按 README 分组；路径固定 |
| `deliverables/stage1/` | 第一阶段交付物：实验报告、第一组结果、补充分析报告（DOCX + PDF）+ MANIFEST |
| `data/`、`data_processed/` | 原始数据、处理后数据与运行轨迹；保持现有路径 |

## 5. 文档

- 索引：`docs/00-索引.md`
- 数据协议：`docs/02-预处理与交接说明.md`
- 决策登记：`docs/03-分叉决策登记表.md`
- 状态台账：`docs/09-状态台账.md`
- 项目导读 / 代码阅读路线：`docs/guides/20-项目导读.md`、`docs/guides/21-代码阅读路线.md`
- 补充分析：`docs/stage1/23-高阶互补补充分析.md`、`docs/stage1/24-结果整合（供复核）.md`
- 归档报告：`docs/stage1/25-第一阶段补充分析报告.md` 与 `deliverables/stage1/第一阶段补充分析报告.docx`
- 方案 C 首轮（C0–C2）：已归档，见 `docs/stage1/28-方案C首轮实验报告.md`
- 方案 C 实验报告：`docs/stage1/28-方案C首轮实验报告.md` 与 `deliverables/stage1/方案C首轮实验报告.docx`
- 第一阶段整体报告：`docs/stage1/29-第一阶段整体实验报告.md` 与 `deliverables/stage1/第一阶段整体实验报告.docx`

## 6. 常见问题

| 现象 | 处理 |
| --- | --- |
| `TypeError: a bytes-like object is required` | 不要用 `pandas.read_hdf`，`src/qe/io.py` 已直读 HDF5 |
| `04` 报配置哈希不一致 | 改过 `experiment_la_v2.yaml`，重跑 `03` |
| `torch.cuda.is_available()` 为 False | 检查是否装成 CPU/旧架构轮子，需 cu132/cu128 |
| 中文乱码 | `$env:PYTHONIOENCODING='utf-8'` |
| `--force` 被拒 | 产物已存在，确认后加 `--force` |

## 7. 上传

原始 h5、临时文件和旧尝试不入库；当前 v2 数据及主线轨迹按既有规则保留在版本管理中。清单见 `AGENTS.md` 第 8 节；上传需用户明确授权。
