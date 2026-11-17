# DES_QE

> **Dynamic Environmental Sensing · Quantum Enhancement**（动态环境感知 · 量子增强）

资源约束下的动态主动感知：每个时刻只选 K 个传感器观测，用统一的冻结重建器恢复全网状态，比较不同选择策略。第一阶段已收尾；**第二阶段进行中**：PEMS-BAY 四档基线、α=0 可加性、高阶效用与 Deep Sets 已完成；F-6 正式通过；等价选点降成本暂停在 E-1；**G 系列**：G-0 通过（C′ 冻结），G-1 构建、G-2R 冒烟与 Intel Lab 实验一关闭；高阶与 Deep Sets 已补跑；**量子模块暂停，计划 11-23 之后先做文献、电路与信息保存方式调研**。

- **看阶段结果**：[第一阶段整体实验报告](docs/stage1/29-第一阶段整体实验报告.md)。
- **取回第一阶段冻结版**：tag `stage1-frozen`（取用命令与身份哈希见[文档索引](docs/00-索引.md)）。
- **看第二阶段准备**：[实验协议（草稿）](docs/stage2/第二阶段实验协议_草稿_2026-11-14.md)、[PEMS-BAY 扩展实验协议（草稿）](docs/stage2/PEMS-BAY扩展实验协议_草稿_2026-11-16.md)、[Intel Lab 实验一扩展协议（G-0）](docs/stage2/IntelLab实验一扩展协议_草稿_2026-11-16.md)、[检查点 A 准备](docs/stage2/第二阶段准备_检查点A_草稿_2026-11-14.md)、[Intel Lab 数据集登记](docs/stage2/数据集登记_IntelLab_草稿_2026-11-14.md)。
- **看第二阶段结果**：[PEMS-BAY 首轮基线](docs/stage2/PEMS-BAY首轮结果_草稿_2026-11-16.md)、[α=0 可加性核验](docs/stage2/alpha0效用可加性核验_2026-11-16.md)、[PEMS-BAY 高阶与集合学习结果](docs/stage2/PEMS-BAY高阶与集合学习结果_2026-11-16.md)、[当前进展简报](docs/stage2/当前进展简报_2026-11-16.md)、[Intel Lab G-3R 正式结果](docs/stage2/IntelLab_G-3正式结果_2026-11-16.md)；协议见 [PEMS 高阶/集合扩展协议](docs/stage2/PEMS-BAY高阶效用与集合学习扩展协议_草稿_2026-11-16.md)；两数据集报告见 [Markdown](docs/stage2/两数据集整体实验报告_草稿_2026-11-16.md) / [两数据集 Word](deliverables/stage2/两数据集整体实验报告_2026-11-16.docx) / [三数据集 Word](deliverables/stage2/三数据集整体实验报告_2026-11-17.docx)。
- **先看项目流程图**：[项目导读中的三张流程图](docs/guides/20-项目导读.md)。
- **保存总流程图片**：[PNG 图片版](docs/assets/stage1/DES_QE_项目总流程.png)。
- **实验一（当前）**：[实验一身份](experiments/exp1_dynamic_sensor_selection/README.md) · [实验一索引](docs/experiment1/00-实验一索引.md) · [正式报告](deliverables/experiment1/三数据集整体实验报告_2026-11-17.docx)
- **找正式交付文件**：[实验一交付清单](deliverables/experiment1/MANIFEST.md)、[第一阶段交付清单](deliverables/stage1/MANIFEST.md)。
- **找协议、分析和台账**：[文档索引](docs/00-索引.md)。
- **读代码与复现入口**：[脚本导航](scripts/README.md)；协作与运行限制见 [AGENTS.md](AGENTS.md)。
- **了解目录规范及本次迁移**：[结构说明](docs/STRUCTURE.md)。
- **DS 新增或归档文件前**：先按 [AGENTS.md](AGENTS.md) 第10节检查存放位置、命名及索引同步要求。

## 1. 环境

项目统一使用 **`des_qe_ds`** 环境（含 PyTorch）。CPU/GPU 由命令参数决定，不是两个环境。

```powershell
conda create -n des_qe_ds python=3.14 -y
conda activate des_qe_ds
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements-ds.txt      # 含 numpy / pandas / scipy / h5py / PyYAML / pytest
```

- 只跑主链（01–08）时也可以只装 `requirements.txt`，但日常统一用 `des_qe_ds`；
- 需要支持 sm_120（RTX 5060）的 torch 构建（cu132/cu128）；
- 版本与迁移说明见 `AGENTS.md` §1–§3 与 `docs/guides/22-环境统一与迁移记录.md`；
- 历史环境 `des_qe314` 仅归档，不再维护。

## 2. 数据

**仓库已自带处理后的 METR-LA v2 数据**（`data_processed/metr_la_v2/`，约 32 MB）
与主线运行结果（`runs/baselines/full_06eab3e7_f0603f42_cd5bfabf/`，约 12 MB），
装好环境即可直接跑第 3 节的“直接运行”。

三个数据集的原始文件说明（来源、结构、缺失、编号对应）见 [data/README.md](data/README.md)。

若要**从原始数据重建**（`01`→`03`），把 METR-LA 原始文件放到：

```
data/
├─ metr-la.h5
├─ pems-bay.h5
└─ sensor_graph/{adj_mx.pkl, graph_sensor_locations.csv, graph_sensor_ids.txt}
```

原始 h5 不随仓库发布；没有它时只能做重建以外的步骤。

## 3. 复现命令（需要复现时使用）

第一阶段已收尾；第二阶段主要实验已完成，日常阅读直接使用已有结果，不需执行以下命令。含 `--force` 的复现命令会覆盖产物，执行前应另存结果或确认覆盖范围。

### 直接运行（仓库已带数据，推荐）

```powershell
$env:PYTHONIOENCODING = 'utf-8'

python scripts/06_bootstrap_stats.py                 # 读现成主线结果，<1 s
python scripts/05_combination_utility.py --smoke     # 组合效用小规模，约 10 s
python scripts/07_high_order_analysis.py --smoke     # 高阶交互小规模，约 20–30 s
python scripts/07b_derive_stats.py --input reports/07_high_order_full_<...>.json
python scripts/08_shared_history.py --order 3        # 共享历史小实验，约 35 s
python -m pytest -q -p no:cacheprovider              # 126 passed + 2 skipped
```

全量补充分析（METR-LA）：`07` 约 12 分钟、`08` 约 35 秒。

PEMS-BAY 的对应入口（需显式给数据集配置）：

```powershell
python scripts/07_high_order_analysis.py --experiment configs/experiment_bay_v2.yaml --combination configs/combination_bay_v2.yaml --high-order configs/high_order_bay_v2.yaml
python scripts/08_shared_history.py --experiment configs/experiment_bay_v2.yaml --order 3 --timesteps 12 --history-seed 2030
python scripts/09_build_set_cache.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml
python scripts/10_train_sets.py --dataset pems-bay --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml --epochs 60 --device cuda
python scripts/10b_ridge_recompute.py --input reports/10_pemsbay_sets_c2_<...>.json --dataset pems-bay --sets-config configs/sets_bay_v2.yaml
python scripts/11_pool_baselines.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml
```

方案 C（同一环境，显式开 GPU 时加 `--device cuda`）：

```powershell
python scripts/09_build_set_cache.py --force   # 约 40 s
python scripts/10_train_sets.py --epochs 60 --force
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
| `configs/` | 17 个 YAML：数据协议、实验配置、组合/高阶/集合参数、Intel Lab 配置（见 `configs/README.md`） |
| `src/qe/` | 数据、重建、选择、指标、交互分析、集合模型与 Intel Lab 解析的公共模块 |
| `scripts/` | 主链 01–06；分析 07 / 07b / 08；方案 C 09 / 10 / 10b / 11；可加性核验 12 |
| `tools/` | 辅助工具：Markdown → Word（`md_to_docx.py`）、结构自检（`check_project.py`） |
| `tests/` | 126 个测试 |
| `docs/` | 根目录为协议与台账；`guides/` 为阅读指南；`stage1/`、`stage2/` 为两阶段分析与报告源码 |
| `reports/` | 机器可读结果与 NPZ 缓存，按 README 分组；METR-LA 与 PEMS-BAY 结果平铺、按前缀区分 |
| `deliverables/stage1/` | 第一阶段交付物：报告 DOCX + PDF + MANIFEST |
| `deliverables/stage2/` | 两数据集整体报告 DOCX + README（PDF 由用户转换） |
| `data/`、`data_processed/` | 原始数据、处理后数据与运行轨迹；保持现有路径 |

## 5. 评价指标

三部分实验各有一个主指标；完整口径与硬规则见 `AGENTS.md` §5.3。

| 实验 | 主指标 | 定义 | 方向 |
| --- | --- | --- | --- |
| 基线（01–06） | **固定分母任务 MAE** | 全网有效单元上的绝对误差；已观测单元误差记 0，但仍计入分母 | 交通数据集速度单位（C 当前仅交通），越低越好 |
| 基线（次） | 未观测 MAE、RMSE、替换比例、选择耗时 | 未观测 MAE 分母随选择变化，只作描述，不跨方法比较 | 描述/参考 |
| A/B（05/07/08） | 集合效用 `U(S)=L(∅)−L(S)` | 加入这组节点比不观测少多少误差 | 交通数据集速度单位（A/B 当前仅交通），越大越好 |
| A/B | 边际 `m`、配对差 `D`、交互 `I2/I3` | 配对差控制节点组成差异；交互为 Möbius 反演后的纯组合效应 | 交通数据集速度单位（A/B 当前仅交通），交互越接近 0 越可加 |
| C（09–11） | 预测 MAE / RMSE、分 K MAE | 分 K（1/2/3）避免三阶集合主导总体 | 交通数据集速度单位（C 当前仅交通），越低越好 |
| C | **选择遗憾** `R` | 枚举最优效用 − 选中集合效用；另报池内随机遗憾与逐日/配对差 | 交通数据集速度单位（C 当前仅交通），越低越好 |

要点：

- 主结果只认固定分母 MAE；未观测 MAE 不能用于跨方法比较；
- 统计用自然日块 Bootstrap（10000 次）+ 族内 Holm，报告区间与效应量；
- A/B 的效用、C 的遗憾都以各自速度/温度单位计，但**池内结果不能与全网四档 MAE 横向比较**；
- 阈值 0.001–0.1 是分析条件，不是业务标准。

## 6. 文档

- 索引：`docs/00-索引.md`
- 数据协议：`docs/02-预处理与交接说明.md`
- 决策登记：`docs/03-分叉决策登记表.md`
- 状态台账：`docs/09-状态台账.md`
- 项目导读 / 代码阅读路线：`docs/guides/20-项目导读.md`、`docs/guides/21-代码阅读路线.md`
- 环境迁移：`docs/guides/22-环境统一与迁移记录.md`
- 全量复跑核验：`docs/guides/23-统一环境全量复跑核验.md`
- 第二阶段交接：`docs/guides/24-第二阶段交接.md`
- 第一阶段整体报告：`docs/stage1/29-第一阶段整体实验报告.md` 与 `deliverables/stage1/第一阶段整体实验报告.docx`
- 第二阶段结果文档：`docs/stage2/`（首轮基线、可加性核验、高阶与集合学习结果、当前进展简报、两数据集报告）
- 第二阶段交付物：`deliverables/stage2/两数据集整体实验报告_2026-11-16.docx`（PDF 由用户转换）

## 7. 常见问题

| 现象 | 处理 |
| --- | --- |
| `TypeError: a bytes-like object is required` | 不要用 `pandas.read_hdf`，`src/qe/io.py` 已直读 HDF5 |
| `04`/`05` 报配置哈希不一致 | 配置与文本产物哈希已按换行归一化；若仍不一致，说明内容确实改了，重跑 `03` |
| `torch.cuda.is_available()` 为 False | 检查是否装成 CPU/旧架构轮子，需 cu132/cu128 |
| 中文乱码 | `$env:PYTHONIOENCODING='utf-8'` |
| `--force` 被拒 | 产物已存在，确认后加 `--force` |

## 8. 上传

原始 h5、临时文件和旧尝试不入库；当前 v2 数据及主线轨迹按既有规则保留在版本管理中。清单见 `AGENTS.md` 第 8 节；上传需用户明确授权。
