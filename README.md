# DES_QE

> **Dynamic Environmental Sensing · Quantum Enhancement**（动态环境感知 · 量子增强）

本地工作区换会话时，从外层 `当前进度表.md` 第 0 节接手。GitHub 上的仓库入口以本 README 和各实验的 README、MANIFEST、REPRODUCE 为准；外层进度表与正式 Word 交付不在本代码仓库中。

实验一三数据集结果已冻结，整合版见 tag `experiment1-integrated-2026-11-23`。实验二 METR-LA 的 PQC V1、QK-0、结构条件化 A2 和路线 C 的 C0 均已按当前协议收口，未取得相对强经典对照的局部选择收益。第三阶段正在分别界定 METR-LA、PEMS-BAY、Intel Lab 的动态 Greedy 质量缺口；正式实验协议尚未确定。当前阶段状态以本地外层进度表为准。

## 0. 已完成实验入口

A2 已完成 48-run 正式训练、验证选模和一次冻结评价。正式运行 `full_58a16e872d554b84` 用时 143.57 分钟；L1 主差值为 −0.002712，0/3 种子方向为正，不进入 L2。

- **实验一身份与复现**：[README](experiments/exp1_dynamic_sensor_selection/README.md) · [MANIFEST](experiments/exp1_dynamic_sensor_selection/MANIFEST.yaml) · [REPRODUCE](experiments/exp1_dynamic_sensor_selection/REPRODUCE.md)
- **实验一文档入口**：[实验一索引](docs/experiment1/00-实验一索引.md) · [协议与评价口径](docs/experiment1/01-实验协议与评价口径.md) · [三数据集整体报告](docs/experiment1/02-三数据集整体实验报告.md)
- **正式交付**：[交付清单](deliverables/experiment1/MANIFEST.md)（Word；PDF 待重转）
- **实验二量子效用学习**：[实验二身份](experiments/exp2_quantum_sensor_selection/README.md) · [索引](docs/experiment2/00-实验二索引.md) · [第二阶段综合说明](docs/experiment2/24-第二阶段综合说明.md) · [PQC V1结果](docs/experiment2/09-METR-LA-PQC-V1初步结果.md) · [QK-0结果](docs/experiment2/14-QK-0结果审核.md) · [A2 L1结果](docs/experiment2/22-A2-2-L1评价结果.md) · [C0经典残差探针结果](docs/experiment2/27-C0经典残差探针结果.md)
- **本地正式阶段交付**：外层 `11.16-11.30/相关文档/` 保存问题定义和阶段报告，`11.16-11.30/实验结果/` 保存总览与分实验结果及其 Word。这两个目录位于本仓库之外；GitHub 阅读以仓库内的实验一报告、实验二综合说明和冻结结果为入口。
- **第二阶段结果整理**：[探索区](docs/exploration/README.md) · [METR-LA 动态决策瓶颈诊断](docs/exploration/动态决策瓶颈诊断_2026-11-29.md) · [动态决策质量缺口诊断](docs/exploration/动态决策质量缺口诊断_2026-11-29.md)（后续实验的参考；新方法尚未立项）
- **通用实现**：[脚本导航](scripts/README.md) · [配置包](configs/README.md) · [结构说明](docs/STRUCTURE.md) · [协作规则](AGENTS.md)

## 0.1 历史

- 第一阶段（METR-LA）冻结：[整体报告](docs/stage1/29-第一阶段整体实验报告.md)；tag `stage1-frozen`；交付见 [stage1 清单](deliverables/stage1/MANIFEST.md)。

## 1. 环境

项目统一使用 **`des_qe_ds`** 环境（含 PyTorch 与 PennyLane）。CPU/GPU 由命令参数决定，不为实验二另建正式环境。

```powershell
conda create -n des_qe_ds python=3.14 -y
conda activate des_qe_ds
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements-quantum.txt # requirements.txt + torch + PennyLane
```

- 只跑主链（01–08）时也可以只装 `requirements.txt`，但日常统一用 `des_qe_ds`；
- 只跑实验一集合模型时可装 `requirements-ds.txt`；实验二 PQC 使用 `requirements-quantum.txt`；
- 需要支持 sm_120（RTX 5060）的 torch 构建（cu132/cu128）；
- 版本与迁移说明见 `AGENTS.md` §1–§3 与 `docs/guides/22-环境统一与复现核验.md`；
- 历史环境 `des_qe314` 仅归档，不再维护。
- PennyLane 0.45.1 使用 `default.qubit` 完成 statevector 与 Torch backprop；PennyLane-Lightning 0.45.0 本轮不承担梯度后端。

## 2. 数据

GitHub `main` 包含三套冻结的加工数据：

| 数据集 | GitHub 仓库中已有 | 克隆后仍缺少 |
| --- | --- | --- |
| METR-LA v2 | `dataset.npz`、图、划分及冻结主线轨迹 | 原始 `metr-la.h5` 与原始传感器图；从原始数据重建时需要另行取得 |
| PEMS-BAY v2 | `dataset.npz`、图、划分、重建器参数及冻结主线轨迹 | 原始 `pems-bay.h5` 与原始传感器图 |
| Intel Lab v1 | `dataset.npz`、图、划分、重建器参数及冻结主线轨迹 | 原始 Intel Lab 文件 |

克隆仓库后，三数据集的冻结加工输入和主线轨迹均可直接使用。若要从原始文件重新生成加工数据，须按下方路径另行取得原始数据，并核对 [data/README.md](data/README.md) 中的 SHA-256。历史试跑与 smoke 轨迹不属于正式复现输入。

三个数据集的原始文件说明（来源、结构、缺失、编号对应）见 [data/README.md](data/README.md)。

若要**从原始数据重新生成加工数据**，先从 [DCRNN 数据说明](https://github.com/liyaguang/DCRNN#data-preparation)及其 [METR-LA / PEMS-BAY 下载目录](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX)取得交通数据；传感器图见 [DCRNN 的 sensor_graph 目录](https://github.com/liyaguang/DCRNN/tree/master/data/sensor_graph)。Intel Lab 原始数据见 [MIT CSAIL 发布页](https://db.csail.mit.edu/labdata/labdata.html)。按下列路径放置，并以 [data/README.md](data/README.md) 所列哈希核对实际副本：

```
data/
├─ metr-la.h5
├─ pems-bay.h5
├─ sensor_graph/{邻接、距离、节点编号与位置文件}
└─ intel_lab/{data.txt.gz, mote_locs.txt, connectivity.txt}
```

直接使用仓库内的加工数据时，不需要下载原始文件；从原始观测重新加工时才需要上述文件。

## 3. 复现命令（需要复现时使用）

第一阶段已收尾；实验一已冻结，日常阅读直接使用已有结果，不需执行以下命令。含 `--force` 的复现命令会覆盖产物，执行前应另存结果或确认覆盖范围。

### 直接运行（仓库已带数据，推荐）

```powershell
$env:PYTHONIOENCODING = 'utf-8'

python scripts/experiment1/06_bootstrap_stats.py                 # 读现成主线结果，<1 s
python scripts/experiment1/05_combination_utility.py --smoke     # 组合效用小规模，约 10 s
python scripts/experiment1/07_high_order_analysis.py --smoke     # 高阶交互小规模，约 20–30 s
python scripts/experiment1/07b_derive_stats.py --input reports/07_high_order_full_<...>.json
python scripts/experiment1/08_shared_history.py --order 3        # 共享历史小实验，约 35 s
python -m pytest -q -p no:cacheprovider                          # 当前结果以本机实际运行为准
```

全量补充分析（METR-LA）：`07` 约 12 分钟、`08` 约 35 秒。

PEMS-BAY 的对应入口（需显式给数据集配置）：

```powershell
python scripts/experiment1/07_high_order_analysis.py --experiment configs/experiment_bay_v2.yaml --combination configs/combination_bay_v2.yaml --high-order configs/high_order_bay_v2.yaml
python scripts/experiment1/08_shared_history.py --experiment configs/experiment_bay_v2.yaml --order 3 --timesteps 12 --history-seed 2030
python scripts/experiment1/09_build_set_cache.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml
python scripts/experiment1/10_train_sets.py --dataset pems-bay --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml --epochs 60 --device cuda
python scripts/experiment1/10b_ridge_recompute.py --input reports/10_pemsbay_sets_c2_<...>.json --dataset pems-bay --sets-config configs/sets_bay_v2.yaml
python scripts/experiment1/11_pool_baselines.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml
```

Intel Lab 与三数据集完整复现命令见 [实验一 REPRODUCE](experiments/exp1_dynamic_sensor_selection/REPRODUCE.md)，根 README 不再复制整套命令。

方案 C（同一环境，显式开 GPU 时加 `--device cuda`）：

```powershell
python scripts/experiment1/09_build_set_cache.py --force   # 约 40 s
python scripts/experiment1/10_train_sets.py --epochs 60 --force
```

### 从原始数据重建（需要 `data/` 中的 h5）

```powershell
python scripts/data_processing/01_check_data.py --dataset metr-la
python scripts/data_processing/02_build_dataset.py --config configs/metr_la_v2.yaml
python scripts/experiment1/03_fit_reconstructor.py        # ~18 min
python scripts/experiment1/04_run_baselines.py            # ~13 min
```

## 4. 目录

| 路径 | 内容 |
| --- | --- |
| `experiments/` | 实验身份与复现入口，每个实验包含 README、MANIFEST 和 REPRODUCE |
| `configs/` | 数据与实验入口配置，`experiment2/` 包含 PQC V1、QK-0 与 A2 |
| `src/qe/` | 数据、重建、选择、指标、交互分析、集合模型、Intel Lab 解析，以及实验二 `quantum/` 最小接口 |
| `scripts/` | 已按职责分组：`data_processing/` 为可复用数据入口，`experiment1/` 保留冻结的03–12编号，`experiment2/`及后续实验在各自目录内从01开始 |
| `tools/` | 辅助工具：Markdown → Word（`md_to_docx.py`）、结构自检（`check_project.py`） |
| `tests/` | 经典与量子实验的回归测试，包括数据、评价隔离、A2 指标及 checkpoint 恢复 |
| `docs/` | 根目录为协议与台账；`experiment1/` 为实验一入口；`experiment2/` 为实验二协议、缓存和环境核验入口；另含指南与历史阶段材料 |
| `requirements*.txt` | 核心、PyTorch 与量子扩展三层依赖；正式实验统一安装进 `des_qe_ds` |
| `runs/experiment2/` | 训练中的日志与 checkpoint、选模清单和验收运行，按实际运行身份定位 |
| `reports/` | 冻结集合缓存与机器结果，按 README 分组，实验二归入 `experiment2/` |
| `deliverables/experiment1/` | 实验一完整技术报告、精简结果报告及交付清单；修订版 PDF 待用户重转 |
| `deliverables/stage1/` | 第一阶段交付物：报告 DOCX + PDF + MANIFEST |
| `data/`、`data_processed/` | 原始数据、处理后数据与运行轨迹；保持现有路径 |

## 5. 评价指标

三部分实验各有一个主指标；完整口径与硬规则见 `AGENTS.md` §5.3。

| 实验 | 主指标 | 定义 | 方向 |
| --- | --- | --- | --- |
| 基线（01–06） | **固定分母任务 MAE** | 全网有效单元上的绝对误差；已观测单元误差记 0，但仍计入分母 | 各数据集原始单位：交通速度或 Intel Lab 温度，越低越好 |
| 基线（次） | 未观测 MAE、RMSE、替换比例、选择耗时 | 未观测 MAE 分母随选择变化，只作描述，不跨方法比较 | 描述/参考 |
| A/B（05/07/08） | 集合效用 `U(S)=L(∅)−L(S)` | 加入这组节点比不观测少多少误差 | 各数据集原始单位，越大越好 |
| A/B | 边际 `m`、配对差 `D`、交互 `I2/I3` | 配对差控制节点组成差异；交互为 Möbius 反演后的纯组合效应 | 各数据集原始单位；绝对幅度越接近 0 越接近可加 |
| C（09–11） | 预测 MAE / RMSE、分 K MAE | 分 K（1/2/3）避免三阶集合主导总体 | 各数据集原始单位，越低越好 |
| C | **选择遗憾** `R` | 枚举最优效用 − 选中集合效用；另报池内随机遗憾与逐日/配对差 | 各数据集原始单位，越低越好 |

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
- 环境与复现：`docs/guides/22-环境统一与复现核验.md`
- 实验二入口：`experiments/exp2_quantum_sensor_selection/README.md`
- 第一阶段整体报告：`docs/stage1/29-第一阶段整体实验报告.md` 与 `deliverables/stage1/第一阶段整体实验报告.docx`
- 实验一扩展结果：已并入 `docs/experiment1/results/` 与 `audits/`；历史阶段草稿由 Git 追溯

## 7. 常见问题

| 现象 | 处理 |
| --- | --- |
| `TypeError: a bytes-like object is required` | 不要用 `pandas.read_hdf`，`src/qe/io.py` 已直读 HDF5 |
| `04`/`05` 报配置哈希不一致 | 配置与文本产物哈希已按换行归一化；若仍不一致，说明内容确实改了，重跑 `03` |
| `torch.cuda.is_available()` 为 False | 检查是否装成 CPU/旧架构轮子，需 cu132/cu128 |
| 中文乱码 | `$env:PYTHONIOENCODING='utf-8'` |
| `--force` 被拒 | 产物已存在，确认后加 `--force` |

## 8. GitHub 中的材料

- **代码与复现入口**：`src/qe/`、`scripts/data_processing/`、`scripts/experiment1/`、`scripts/experiment2/`、`configs/`、`tests/`、`requirements*.txt`，以及两个实验在 `experiments/` 下的 README、MANIFEST、REPRODUCE。
- **结果与身份**：仓库内的 `docs/experiment1/`、`docs/experiment2/`、`reports/`、受 Git 跟踪的 `runs/experiment2/`，以及三套正式 `data_processed/` 数据和主线轨迹。实验二的冻结结果从[身份入口](experiments/exp2_quantum_sensor_selection/README.md)进入。
- **不随代码仓库发布**：原始观测文件、历史试跑与 smoke 轨迹、临时文件，以及位于仓库外层的阶段 Word/Markdown 交付。原始文件获取入口见第 2 节。

`main` 还包含第三阶段的问题定义草案与探索性参照；它们不是已完成的第三阶段正式实验。推送操作按用户当次授权执行。
