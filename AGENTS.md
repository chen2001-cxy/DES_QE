# AGENTS.md — 项目运行与依赖约定

**目录迁移提示（2026-12-02）**：当前本地仓库位于 `Code/qes/`；实现位于 `qes/`，原始数据与加工数据分别位于 `data/original/`、`data/processed/`，机器产物位于 `qes/results_middle/`，实验文档与复现材料位于 `docs/products/`、`docs/recurrence/`、`docs/delivery/`，跨实验记录位于 `docs/records/`，文档总入口为 `docs/README.md`。旧章节中的 `scripts/`、`configs/`、`src/qe/`、`data_processed/`、`runs/`、`reports/` 和 `experiments/` 是生成时路径，当前可由 `qe.paths.RepoRoot` 映射；当前命令见各实验 REPRODUCE。接线、结构自检、C0 历史归档只读校验和实验一文档历史哈希核验均已通过；正式复现未运行，初次布局迁移已记录于提交 `22047c5`，records 整理与索引合并已记录于提交 `c69fd30`；后续文件放置按第 10.1 节执行。核对口径见[结构说明](docs/STRUCTURE.md)。原始数据和 `try/` 个人尝试区不得提交到 Git。以下历史实验身份及分工约束继续有效。

本文件是给后续所有 agent / 协作者的硬约定，优先级高于各脚本里的示例命令。
**第一阶段（截至 11-15）已收尾**，项目当前状态见第 0 节。

除本文件的项目专用规则外，还必须遵守外层 `AGENTS.md` 的“整体核对与完整规划原则”。结构设计和实验规划不得采用用户补一项、方案追加一项的方式推进。

会话交接从外层[当前进度表](../../当前进度表.md)第 0 节开始；研究目标、工作节点与分支依据结合该表和各实验协议确认。

## DS 与 Codex 的代码协作及规则维护（硬规则）

- **DS 负责代码实施**：项目代码的新增、修改、修复、重构和性能优化，以及相应配置、测试和运行脚本的调整，均由 DS 完成。
- **Codex 负责审核、建议与项目总入口维护**：Codex 以静态代码审查、性能瓶颈判断、协议一致性检查、结果与产物核验为主，并持续维护本 `AGENTS.md`、项目根 `README.md` 与 `docs/STRUCTURE.md` 的规则、导航、目录职责和经核验的当前状态。
- DS 在每次交付时说明环境、依赖、目录、命令接口、测试与阶段状态的变化；Codex 复核后决定三个项目总入口需要更新的内容。无法从仓库和已有产物确认的事实由 Codex 向 DS 核实，不得自行补写。DS 不再把直接编辑这三个文件作为代码交付的默认步骤，用户明确要求时除外。
- DS 如需新增顶层目录、改变目录职责、移动或合并正式文件、调整实验分层，必须先向 Codex 说明目的、旧路径与新路径、引用影响和产物身份影响。Codex 审核后决定结构变更并更新 `docs/STRUCTURE.md`。既定目录职责内的普通文件增删不需要逐项审批。
- Codex 不得因发现代码问题而直接修改代码，也不得代替 DS 实施性能优化；应先把可定位、可执行的修改要求交给 DS，再审核 DS 的修正结果。
- 只有用户在当次任务中**明确要求 Codex 直接修改代码**时，Codex 才可写入代码文件；该授权仅适用于当次明确指定的范围，不能沿用到后续任务。
- 在 DS 尚未完成或仍在编辑代码时，Codex 应暂停正式审核，避免基于中间版本形成失效结论或与 DS 发生并行写入冲突。

## 阶段工作节奏

- **每阶段前 7 天用于探索与文献阅读。** 可以编写探索代码、运行探索性尝试、比较不同方向，同时配合用户阅读文献，讲清思路、观察和疑问，使用户能够理解和判断所做工作。
- **从第二周起开展正式实验设计与执行。** 结合探索所得和用户反馈确定正式方案，按方案需要选择性复用第一周的代码与方法，必要时重新实现。探索分支可以独立结束；正式实验的代码、流程和依赖以正式方案为依据，探索产物沿用时保留其原有身份及数据用途。代码实施与审核继续遵循 DS 和 Codex 的分工。

## 0. 当前状态（2026-12-01）

| 项 | 状态 |
| --- | --- |
| 阶段 | 第二阶段已收尾；第三阶段已启动三数据集动态 Greedy 质量缺口的问题界定，正式协议、实现和运行未启动。分别复盘 METR-LA、PEMS-BAY、Intel Lab 的冻结选择与重建轨迹；静态 Greedy 等对照按数据集实际语义使用，不预设共同失利规律。“主动动态”的具体方法与评价口径仍待讨论；实验一结果保持冻结，实验二各已关闭路线保持原身份。细节见外层当前进度表第 0 节 |
| 实验一（冻结） | 已完成并冻结；身份与复现入口见 `experiments/exp1_dynamic_sensor_selection/`，当前状态见 [当前进度表](../../当前进度表.md) |
| 实验二（PQC V1） | 16/16 评价完成。M1 相对 M3、M6 的平均遗憾差分别为 −0.01414、−0.01991，均为 0/3 正向种子；CNOT 消融 `R_M2−R_M1=+0.00794`，3/3 正向但未转化为任务收益。资源成本与结果身份已冻结 |
| 实验二（量子核） | 完整 QK-0 已完成。QK-B 验证遗憾 0.03454，高于相对最佳经典核的准入值 0.03308；核诊断和资源门槛通过，但选择质量门槛失败，因此不进入 QK-1 |
| 实验二（A2） | 正式运行 `full_58a16e872d554b84` 完成 48 个训练任务，墙钟 143.57 min；验证段冻结 `C*=M6`。L1 中 E-PQC-C 遗憾 0.050064，高于 M6 的 0.047352，主差值 −0.002712、0/3 正向，未通过并停止于 L1 |
| 实验二（路线 C / C0） | 3 seeds × 3 folds 的 M6 OOF 与 Ridge/MLP 经典残差探针均已完成；验证 seen 遗憾从 M6 的 0.044857 升至 0.046311/0.046343，C0 gate 未通过。量子残差、C0 评价段与 L2 未启动；见 `docs/experiment2/27-C0经典残差探针结果.md` |
| 代码 | `src/qe/` 公共模块（含 `intel_lab.py` 与 `quantum/` 最小接口）；数据入口位于 `scripts/data_processing/`，实验一入口位于 `scripts/experiment1/`，实验二接线检查位于 `scripts/experiment2/` |
| 实验一 C0–C2 集合学习 | 已完成：集合模型未显示稳定的选择优势；见 `docs/stage1/29-第一阶段整体实验报告.md` 第 5 节。不要与实验二候选“路线 C：经典底座 + 量子残差”混淆 |
| 数据 | `data_processed/metr_la_v2/` 已重建（配置 `f0603f42…`、参数 `cd5bfabf…`、数据 `06eab3e7…`） |
| 第三数据集 | Intel Lab 原始文件在 `data/intel_lab/`（已忽略、不入库）；G-1~G-3 已生成 `data_processed/intel_lab_v1/`（52 节点、6624 步）；G-3 为 200 组合、四档、6 日块 bootstrap |
| 主线运行 | `full_06eab3e7_f0603f42_cd5bfabf`（52 条、104 个文件） |
| 统计 | 第一阶段 12 个主对比 Holm 后**全部 p < 0.05**（修正后最大 0.042，见 `docs/experiment1/audits/日块Bootstrap勘误.md`）；`06` 自校验通过 |
| 测试 | DS 报告 C0 探针及第二阶段整合后为 202 passed、2 skipped；Codex 未据此重跑全套测试 |
| 文档 | 各实验索引、环境说明及历史记录由 [文档索引](docs/README.md) 组织 |
| 仓库 | `https://github.com/chen2001-cxy/qes`；已推送过基线，后续本地提交默认不推送（见第 11 节） |

冻结结果按对应清单取用。历史 `raw`/`interval_normalized` 分支和已整理的阶段过程文档从 Git 追溯。

### 0.1 项目研究模块之间的逻辑关系（硬规则）

- 研究主线导航见外层 [当前进度表](../../当前进度表.md)。阶段目标、研究路线、实验编号与执行检查点分别组织工作；最小阶段交付已完成后，仍可继续研究任务针对性，候选方法的关闭不等于整个阶段或研究方向关闭。
- 第二阶段路线 A 的 A2 已完成训练—选模—评价闭环，并因 L1 未通过停止，不进入全网 L2。路线 C 的 C0 折外基础预测和经典探针也已完成，gate 未通过，不训练量子残差。第三阶段先分别分析三个数据集动态 Greedy 的质量缺口，再讨论主动动态感知所需信号及方法；具体触发规则、协议、实现与运行尚未裁决。
- 第二阶段 A2、C0 和综合说明均已收口。后续审核应围绕新研究问题及独立实验身份展开；已覆盖的实现和回归测试不反复新增检查点。新增阻塞项须说明它会影响哪项研究判断或运行结果。

- 正式实验、探索实验、消融、数据集适配和方法分支默认是可独立成立的研究模块，不是必须依次得到正结果的流水步骤。时间顺序和“实验一、二、三”等名称用于组织项目，不自动建立科学依赖。
- 只有当某模块的正式协议明确把另一模块的冻结产物列为输入时，二者才构成工程依赖；依赖的是指定的数据、参数、缓存或接口，不是对方必须得到某种结论。
- 实验一已经建立经典动态选择、局部集合效用和集合学习基线；其结果是“动态选择效果具有数据依赖性、稳定高阶互补证据不足、Deep Sets 未显示跨数据集稳定选择优势”。这些发现用于确定后续对照和解释背景，**不证明量子模型必要，也不否定从量子模型、量子核或组合优化等其他角度继续研究。**
- 共享数据或代码只表示工程复用，不表示研究问题相同。每个实验都应有自己的问题定义、协议、配置、运行身份、结果与停止条件；不得把一个实验的负结果写成另一个实验不能开展的理由，也不得把一个实验的正结果直接写成另一个实验的机制证据。
- 若不同实验后来出现可联系的现象，再通过配对分析、分层、相关性或消融研究联系；在观察和验证之前，不预设因果关系。
- 文件夹负责表达模块归属，编号只在所属文件夹内表示内部顺序。实验一保留03–12是历史溯源要求；实验二、实验三及未来正式实验均可在各自目录从01开始，编号不得被解释为实验依赖。

## 1. 运行环境

| 项目 | 值 |
| --- | --- |
| conda 环境 | **统一使用 `des_qe_ds`**（含 PyTorch 与 PennyLane）；历史环境 `des_qe314`、个人练习环境 `des_qe_pl` 不用于正式实验 |
| Python | 3.14.7 |
| 计算设备 | 默认 CPU；方案 C 训练/推理按 `--device cuda` 启用 GPU，其余 NumPy/SciPy 计算仍在 CPU |
| GPU | RTX 5060 Laptop，8151 MiB，sm_120；torch 2.15.0+cu132 |
| 依赖清单 | 核心 `requirements.txt`；`requirements-ds.txt` 增加 torch；`requirements-quantum.txt` 再增加 PennyLane 与 PennyLane-Lightning |

```powershell
conda activate des_qe_ds
$env:PYTHONIOENCODING = 'utf-8'
python scripts/experiment1/06_bootstrap_stats.py        # 例：直接跑实验一主链脚本
```

⚠️ Windows 上未激活环境时不要用裸 `python`：PATH 里的 `python.exe` 可能是 Microsoft Store 占位符。
不激活时可用 `D:\anaconda3\envs\des_qe_ds\python.exe` 显式指定。

## 2. 依赖管理（硬规则）

**动笔写新代码之前，先判断它是否需要当前环境没有的包。如果需要，停下来告诉用户，不要自己装。**

提需求时一次性说明四件事：包名与用途、为什么现有依赖不够、安装命令、不装的替代方案。
用户装好并确认后，再继续写代码 / 跑实验：核心依赖改 `requirements.txt`；PyTorch 扩展改 `requirements-ds.txt`；实验二量子依赖改 `requirements-quantum.txt`。

**禁止**：自行 `pip install` / `conda install` / `conda create`；脚本里自动装包；
静默换实现；为绕开缺包而降低实验口径。

**统一环境 `des_qe_ds` 已包含**：numpy、pandas、scipy、h5py、PyYAML、pytest、torch、PennyLane、PennyLane-Lightning。
不要再新建第二个环境来"保护"实验；隔离需求用分支/产物命名解决，不靠环境。

## 3. 当前依赖（2026-11-24 核对，环境 `des_qe_ds`）

| 包 | 版本 | 用途 |
| --- | --- | --- |
| numpy | 2.5.4 | 全部数组运算 |
| pandas | 3.1.0 | CSV / 时间索引（**不要用 `pandas.read_hdf`**，见下） |
| h5py | 3.16.0 | 读 `data/metr-la.h5`、`pems-bay.h5` |
| scipy | 1.18.1 | 稀疏矩阵、连通分量 |
| PyYAML | 6.0.3 | 读 `configs/*.yaml` |
| pytest | 9.2.0 | 测试 |
| torch | 2.15.0+cu132 | 方案 C（Deep Sets），CPU/GPU 均可 |
| PennyLane | 0.45.1 | 实验二 PQC V1；正式后端为 `default.qubit` |
| PennyLane-Lightning | 0.45.0 | 随 PennyLane 安装；已确认设备可创建，本轮不用于 Torch backprop |

校验：

```powershell
D:\anaconda3\envs\des_qe_ds\python.exe -c "from importlib.metadata import version; import numpy,pandas,h5py,scipy,yaml,pytest,torch,pennylane; print(numpy.__version__,pandas.__version__,h5py.__version__,scipy.__version__,yaml.__version__,pytest.__version__,torch.__version__,pennylane.__version__,version('pennylane-lightning'))"
```

### 3.1 三方同步规则（硬规则）

任何依赖变更必须同步环境本身、本节表格和对应依赖文件：核心依赖进 `requirements.txt`，PyTorch 扩展进 `requirements-ds.txt`，实验二量子扩展进 `requirements-quantum.txt`；直接依赖均用 `==` 钉死。完整解析结果另存 `docs/assets/env/` 环境快照。
不一致时以实际环境为准，立即回改文档与依赖文件。

### 3.2 历史环境与统一记录

| 项 | 历史 `des_qe314` | 当前 `des_qe_ds` |
| --- | --- | --- |
| Python | 3.14.10 | 3.14.7 |
| numpy / pandas / scipy / h5py / PyYAML | 2.5.4 / 3.1.0 / 1.18.1 / 3.16.0 / 6.0.3 | 完全一致 |
| pytest | 9.1.1 | 9.2.0 |
| torch | 无 | 2.15.0+cu132 |

- 第一阶段历史结果由 `des_qe314` 实际运行，**该事实不修改**；版本清单见 `docs/assets/env/des_qe314_conda_export.txt`；
- 迁移验证（测试 + 冒烟数值对照）与迁移清单见 `docs/guides/22-环境统一与复现核验.md`；
- `des_qe314` 保留但不维护，确认无其他项目依赖后再由用户决定删除。

## 4. 一个容易踩的坑

`metr-la.h5`、`pems-bay.h5` 由 pandas 0.15 时代写出，**不能用 `pandas.read_hdf` 读**；
`src/qe/io.py` 已按 HDF5 固定格式（`axis0` / `axis1` / `block0_values`）直读。
不要降级 pandas 或安装 `tables` 来"修复"。

## 5. 项目进度与门闸

- 第一阶段交付已完成：可运行基线、第一组结果、数据协议、复现说明；
  正式结果在 `deliverables/stage1/`，测试 72 passed + 2 skipped。
- 组合效用只作**初步证据**（9 个局部池、0–3 个被选节点、τ=0.1），
  **不得**写成"高阶互补不存在"；严格验证与池规模/τ 敏感性属第二阶段。
- 第二阶段**历史计划**：三节点以上定量分析 → 经典高阶效用模型 → 4–6 比特 PQC V1 →
  纠缠/非纠缠与容量匹配经典对照。**以上不纳入 11-15 交付，也不是当前验收条件。**
- 实验一当前范围及数据集结论见[三数据集摘要](docs/products/experiment1/03-实验一三数据集结果摘要.md)。新方法按独立协议确定训练、验证、正式局部评价及条件性全网验证；关键裁决点见[当前进度表](../../当前进度表.md)，同一执行器的修复与回归集中交付。
- 每个数据协议 / 重建器 / 选择策略选择都要在 `docs/records/03-分叉决策登记表.md` 登记为可回滚分叉。

### 5.1 什么改动需要重跑（避免无谓等待）

| 改动 | 需要重跑 |
| --- | --- |
| `configs/metr_la_v2.yaml`（数据协议） | `02` → `03` → `04` → `06` |
| `configs/experiment_la_v2.yaml`（重建器/选择） | `03` → `04` → `06`（`04` 会先因哈希不一致拒绝） |
| `configs/combination.yaml` / `configs/high_order.yaml` | 只重跑 `05` / `07`（`07b` 只读缓存） |
| `src/qe/` 的 recon / select / metrics / intel_lab | 受影响的步骤 |
| 文档、索引、README | **不需要** |

全量耗时：`03` ≈ 18 min，`04` ≈ 13 min，`05` 全量 ≈ 52 min（未启优化时）。
`recon.trajectory` 支持 `eval_steps`：`blend` 先验下只求解抽样时刻、仍逐步更新历史状态，
`07` 全量由 48 min 降到 **12 min**（`05` smoke 由 253 s 降到 10 s）；与全程求解在 rtol=1e-12、atol=1e-12 内一致。
`persistence` 依赖上一步重建值，禁止跳步；`ewma` 当前也限制跳步（它只用旧先验与当前观测），是否开放需单独测试。
`_solve` 增加了按有效掩码的 LRU Cholesky 缓存（容量 32，记录命中/未命中）；`combine.day_block_bootstrap` 改为按日的和与计数重采样，避免拼接整日数组。
跨池去重未实施：9 池按全局节点集合去重后重复比例约 17.7%，但当前 12 分钟可接受，暂后于正确性修正。

## 5.2 代码更新与入口维护（硬规则）

- 任何代码、配置、脚本、测试或目录结构的改动，DS 必须在交付说明中列出新增/删除的脚本与模块、命令接口、产物路径、测试结果、当前状态与哈希变化。
- DS 负责同步与实现直接相关的目录 README、索引和 MANIFEST；项目根 `README.md`、项目内 `AGENTS.md` 与 `docs/STRUCTURE.md` 由 Codex 在审核这些变化后统一维护。
- 代码改动缺少必要的入口文档或变更说明，视为未完成；不能通过让 DS 机械改写 `AGENTS.md` 代替真实的状态核验。
- 文档-only 改动不需要重跑实验；代码改动是否需要重跑见 §5.1。

### 5.3 三部分实验的评价指标（硬口径）

| 实验 | 指标 | 定义 | 单位 / 方向 |
| --- | --- | --- | --- |
| 基线（01–06） | **固定分母任务 MAE**（主） | 全网有效单元上的绝对误差；已观测单元误差记 0 但仍计入分母 | 交通速度单位（待核验）；Intel Lab 为 °C，越低越好 |
| 基线 | 未观测 MAE（次） | 只在“未选且有效”的单元上算 | 速度单位（Intel Lab °C），仅描述，不可跨方法比 |
| 基线 | RMSE / 有效单元 / 掉线步 / 替换比例 / 选择耗时 | 误差形态、评价域、切换开销与计算开销 | 速度单位（Intel Lab °C）、个、步、0–1、秒 |
| A/B（05/07/08） | 集合效用 U(S)=L(∅)−L(S) | 加入该集合比不观测少多少误差 | 交通数据集速度单位（A/B 当前仅交通），越大越好 |
| A/B | 边际 m、配对差 D | m=U(B∪{i})−U(B)；D 控制同节点同时刻的组成差异 | 交通数据集速度单位（A/B 当前仅交通），越接近 0 越可加 |
| A/B | 二阶/三阶交互 I2、I3 | Möbius 反演，扣掉低阶后的纯交互 | 交通数据集速度单位（A/B 当前仅交通），非零表示互补 |
| A/B | 超阈计数、相对强度、日块 CI、符号稳定性 | 阈值 0.001–0.1 为分析条件；CI 用自然日重采样 | 个/%、无量纲、交通数据集速度单位、0–1 |
| C（09–11） | 预测 MAE / RMSE、分 K MAE | 预测效用与真实效用之差；分 K 避免三阶集合主导 | 交通数据集速度单位（C 当前仅交通），越低越好 |
| C | **选择遗憾 R** | R=枚举最优效用−选中集合效用 | 交通数据集速度单位（C 当前仅交通），越低越好 |
| C | 池内随机遗憾、配对差、逐日遗憾、种子波动 | 同预算随机基线；Deep Sets 与对照逐上下文配对 | 交通数据集速度单位（C 当前仅交通），越低越好 |

**硬规则**：

1. 主结果只认**固定分母 MAE**；未观测 MAE 的分母随选择变化，不得用于跨方法比较。
2. 统计必须报告效应量与区间（自然日块 Bootstrap 10000 次），族内 Holm 校正，不能只报 p 值。
3. A/B 的效用、C 的遗憾都以各自速度/温度单位计，但**池内结果不能与全网四档 MAE 横向比较**。
4. C 必须同时报告总体与分 K（1/2/3），并给出逐日与三种子配对差，不能只报总体均值。
5. 任何阈值（0.001–0.1）都是分析条件，不是业务标准；报告中必须注明。

## 6. 运行报告约定

每次运行脚本后，报告耗时与关键中间量：

- 单条命令：实测秒数；
- 整批实验：总耗时、单次平均、最慢一档；
- 比历史慢一倍以上时，先查环境与负载，再继续。

## 7. 分叉优先

真正含糊的选择（评价口径、标准化、时间先验、贪心权重、输出策略）先并行试两条分支：
配置加开关 → 同数据同评价各跑一遍 → 写差异表 → 证据定主线 → 另一条登记进 `docs/records/03-分叉决策登记表.md` 作消融。
如果差异小于噪声，就写"当前数据无法区分"，不要假装选出更优。

> 注意：阶段收尾时**已删除**探性的变异性分支（`raw` / `interval_normalized`）与 `04b` 脚本，
> 因为问题定义未登记它们。新增分支前先确认用户与问题定义允许。

## 8. GitHub 工程结构

### 8.1 需要提交

```text
Code/qes/                     # 当前 Git 仓库根目录
├─ README.md  AGENTS.md  requirements*.txt  pytest.ini  .gitignore
├─ data/
│  ├─ README.md
│  └─ processed/              # 共享加工数据、冻结轨迹及实验二索引
├─ docs/
│  ├─ README.md  STRUCTURE.md
│  ├─ records/                # 01 核验、02 交接、03 决策、09 台账
│  ├─ products/               # 实验、探索、数据处理与临时文档
│  ├─ recurrence/             # 实验身份、MANIFEST 与 REPRODUCE
│  └─ delivery/               # 正式交付
└─ qes/
   ├─ README.md
   ├─ configs/                # 数据与实验配置
   ├─ src/qe/                 # 库代码
   ├─ scripts/                # 数据处理、实验一至三入口
   ├─ tests/                  # 回归及身份守卫
   ├─ tools/                  # 结构与归档自检
   └─ results_middle/        # 正式机器报告与运行结果
```

上述目录内凡未被明确忽略的现有文件随整个仓库提交，不在目录内抽取单个文件。Git 不跟踪空目录；`docs/products/process/`、`docs/products/temp/` 暂为空时不会出现在提交中。

### 8.2 不提交

| 路径 | 原因 |
| --- | --- |
| `data/original/`（含外部 h5、图和 Intel Lab 输入） | 外部原始数据，已忽略 |
| `try/` | 用户个人尝试区，已忽略 |
| `data/processed/metr_la/**`（历史 v1 输出） | 历史协议且体积大，保持忽略 |
| `data/processed/pems_bay_v2/runs/recon_fit/history/`、`runs/baselines/partial_*/` | PEMS-BAY 历史参数与部分试跑；正式加工数据及冻结主线轨迹入库 |
| `data/processed/intel_lab_v1/runs/baselines/smoke_*/` | Intel Lab 接线试跑；冻结主线轨迹入库 |
| `qes/results_middle/reports/*_smoke_*` | 接线试跑，不作正式结果 |
| `__pycache__/`、`.pytest_cache/`、`pytest-cache-files-*/`、`tmp/` | 缓存与临时 |
| `.idea/` | IDE 配置 |

### 8.3 上传检查清单

1. 从当前仓库根目录整体暂存所有未忽略的文件，包括目录迁移产生的旧路径删除与新路径添加；核对 `.gitignore` 对原始数据、个人尝试区、历史试跑和缓存的排除效果，正式加工输入与冻结主线轨迹应在 `data/processed/` 中受 Git 跟踪；
2. `docs/README.md` 的分组、链接与实际目录一致；
3. 以当前提交的测试记录与对应环境为准。准备发布时核对相关回归及结构自检；
4. 文档中无本机绝对路径（统一 `conda run -n <你的环境名> python`）。

### 8.4 推送

仓库已推送到 `https://github.com/chen2001-cxy/qes`（`main`）。
本机沙箱内 `git push` / `git fetch` 走 SSH 会因命名管道被拦而失败（`couldn't create signal pipe`），
原因、处理顺序与四种通道见 §9.1。
**推送前必须先看第 11 节：默认只本地提交，上传需用户明确授权。**

## 9. 本机沙箱与工具约束（2026-11-13 记录）

### 9.1 ssh 推送被沙箱拦截（2026-11-14 复核）

现象（`git push`、`git fetch`、`git ls-remote` 走 SSH 时都会立刻失败）：

```text
ssh.exe: *** fatal error - couldn't create signal pipe, Win32 error 5
fatal: Could not read from remote repository.
```

原因：Windows OpenSSH 启动时需要创建命名管道（signal pipe），而 workspace-write / read-only 沙箱禁止
`CreateNamedPipe`；与密钥、网络、仓库权限无关。**只读的 `ls-remote` 同样失败**，可用它把这类故障与鉴权失败区分开。

处理顺序（默认只用前两条，按最小授权原则）：

1. **单条命令提权**：把这一条 `git push` 以完整权限重跑，随后在同一权限下 `git ls-remote origin main`
   核对哈希。审批可见、作用范围最小，是 agent 场景的默认做法。
2. **用户在普通 PowerShell 执行**：`git push origin main`。零权限变换，最稳。
3. **改走 HTTPS + 个人访问令牌**（2026-11-14 核对：本机未装 GCM、无 `gh`、无 `GITHUB_TOKEN`/`GH_TOKEN`）：
   `git push https://<token>@github.com/chen2001-cxy/qes.git main`。令牌只从环境变量读取，
   不写进 `.git/config`、不写进仓库、不贴进对话。
4. **离线备份**（不需要网络）：`git bundle create des_qe_backup.bundle --all`，
   需要时 `git clone des_qe_backup.bundle`。

铁律：失败一次就停，不重试、不 `--force`、不在脚本里自动 ssh；推送后必须用 `git ls-remote` 核对远端哈希。

### 9.2 其他约束

- **workspace-write 依赖固定临时目录**：`C:\Users\cxy\AppData\Local\Temp\dsh-5hp7tK`。
  该目录被清理后，沙箱后端会报 `--temp is not an existing directory`，所有命令只能走完整权限。
  处理：重新创建该目录即可；DSH 重启后若换了新名字，按报错路径创建。
- **LibreOffice 导出/渲染**需要写临时目录，在 workspace-write 下可能 `EPERM`，
  必要时用完整权限执行 `node <libreoffice-kit cli> convert/render`。
- **`tools/md_to_docx.py`** 必须显式给 `--src` 与 `--dst`（默认值已移除）。
  公式以 Cambria Math 文本呈现：尝试生成 OMML 原生公式时 LibreOffice 渲染为空白，
  因此改用文本公式；若必须原生公式对象，在 Word 中手动插入 Equation 或安装 pandoc。
  表格后以 `注：` 开头的段落会生成 9pt 小字并紧贴表格下方；表格单元格内不要用反引号或转义竖线（会破坏列）。标题不设 `keep_with_next`/`page_break_before`，避免末节单独占页。
- **配置哈希按换行归一化**：`qe.io.sha256_file_normalized` 在计算实验配置哈希前把 CRLF/LF 统一为 CRLF，保证同一配置在 Windows、Linux 与归档解压后身份一致；文本产物（json/txt/csv/yaml/md）同样归一化，npz/npy 等二进制仍按原始字节校验。
- **报告排版约定**：表格设 `cantSplit` + 首行重复 + 单元格 keep-with-next；
  列表用手动编号（每节从 1 开始）；不在第一阶段报告里安排后续阶段路线。

## 10. 文档与交付物维护

- `docs/18`、`docs/19` 的 Markdown 已删除，内容只保留在 `deliverables/stage1/`；
  需要改报告时先从 git 历史取回源文件，再重新生成，不要直接改 docx 内容。
- `docs/stage1/` 只保留 29 号整体报告源码（阶段内分析记录已并入）；`docs/guides/` 保存 20/21 阅读指南与 22 环境与复现记录。20 已包含项目总流程、动态选点单步流程、高阶探索与集合学习关系三张 Mermaid 图；流程有变时同步维护。
- `reports/README.md` 只列当前结果；不要再建 `archive/`。
- 总流程图 PNG 位于 `docs/assets/stage1/DES_QE_项目总流程.png`，与项目导读中的总流程对应；流程调整时同步图片与 Mermaid 源。
- 第一阶段交付物只放 `deliverables/stage1/`，不要把根 README、AGENTS、requirements 复制进去；该目录自己的 MANIFEST 是交付清单，应保留。

### 10.1 当前目录规范（2026-12-02）

本节规定后续新增、修改和归档文件的位置，以仓库根目录 `Code/qes/` 为基准。历史协议与冻结清单中的旧路径用于溯源；新文件按下表放置。完整结构由 `docs/STRUCTURE.md` 维护。

总入口为根 `README.md`；文档总入口为 `docs/README.md`。简单说明集中在对应层 README，只有具有独立协议或复现要求时才新增子目录 README。

| 文件用途 | 应放位置 | 约束 |
| --- | --- | --- |
| 项目入口、协作规则、依赖和 Git 配置 | 仓库根目录 | 不放实验输出、一次性脚本或报告 |
| 数据与实验配置 | `qes/configs/` | 共享数据配置沿用原位；新实验配置按 `experimentN/` 分组 |
| 可复用实现 | `qes/src/qe/` | 按功能组织；入口调用公共模块，不复制整套工程 |
| 数据处理入口 | `qes/scripts/data_processing/` | 跨实验复用；处理协议文档放 `docs/products/process/` |
| 正式实验入口 | `qes/scripts/experimentN/` | 编号仅在目录内有效；现有实验一 03–12 编号保留 |
| 探索代码与配置 | 按需建 `qes/scripts/exploration/<主题>/`、`qes/configs/exploration/<主题>/` | 第一周可独立尝试；转入正式实验时按正式方案选择性复用，记录来源 |
| 测试、维护工具 | `qes/tests/`、`qes/tools/` | 按模块或实验分组；脚本入口登记在 `qes/scripts/README.md` |
| 原始输入 | `data/original/` | 仅本地使用，受 `.gitignore` 排除；来源说明在 `data/README.md` |
| 共享加工数据 | `data/processed/<数据集>/` | 既有冻结参数和轨迹沿用原位与身份 |
| 实验专用加工数据 | `data/processed/experimentN/` | 与共享底座区分，记录数据来源与处理配置 |
| 模型、checkpoint 和训练记录 | `qes/results_middle/runs/experimentN/<运行身份>/` | 每次正式运行具有独立身份，不覆盖冻结运行 |
| 机器结果、指标、缓存和诊断 | `qes/results_middle/reports/experimentN/` | 既有实验一平铺结果保持原位；新增实验按目录分组 |
| 探索运行与结果 | `qes/results_middle/runs/exploration/<主题>/`、`qes/results_middle/reports/exploration/<主题>/` | 按需创建；明确标注探索用途，不自动变成正式实验结果 |
| 文档总入口与结构说明 | `docs/README.md`、`docs/STRUCTURE.md` | docs 根只保留这两个入口；原 00 索引已合并，不再另建 |
| 跨实验核验、交接、决策与台账 | `docs/records/` | 01、02、03、09 记录优先就地维护 |
| 实验协议、分析与报告源码 | `docs/products/experimentN/` | 与对应实验一致；相关图表放在所属主题目录中 |
| 探索、非探索阶段临时实验、数据处理说明 | `docs/products/exploration/`、`temp/`、`process/` | 遵循 `docs/README.md` 的职责定义；完成后按证据与用途归档 |
| 实验身份与复现材料 | `docs/recurrence/<实验身份>/` | README、MANIFEST、REPRODUCE；保留原始生成身份 |
| Word、Excel 等正式交付 | `docs/delivery/experimentN/` 或 `stageN/` | 阶段编号由用户确定；交付版对应报告源码和清单 |
| 短期调试与临时输出 | `qes/tmp/` | 已忽略；需要保留的证据转入正式记录位置 |
| 用户个人尝试 | `try/` | 用户维护、Git 忽略；agent 不将其作为探索代码默认目录 |

新目录在实际需要时创建。第一周探索与第二周正式实验的衔接按“阶段工作节奏”执行，不能把全部探索代码和流程自动延续。既有冻结配置、清单及产物保留生成时内容，目录规范不构成重跑授权。

### 10.2 命名、版本与后续阶段

1. **脚本编号在所属目录内独立管理。** `data_processing/` 保留 01–02；实验一现有 03–12 是冻结历史编号，不因目录迁移重排；`experiment2/`、未来的 `experiment3/` 等各自从 01 开始。目录已经提供实验身份，不用编号制造实验之间的先后依赖。新增前只需在所属目录内查重。
2. **避免模糊文件名。** 不新增“最终版2”“最新”“新建文档”等文件。新报告草稿采用“主题_草稿_YYYY-MM-DD.md”，确认后在索引中标明当前版本；正式交付文件按用户要求另存，不擅自覆盖。
3. **过程记录归入所属阶段。** 只在用户要求或确有溯源价值时新建独立记录，使用“YYYY-MM-DD_主题_审核记录.md”等明确名称。同一检查点的简短进度优先追加状态台账，不每轮制造一份重复总结。旧稿默认通过 Git 追溯，不自行重建已清理的 history/archive；用户要求保留独立历史副本时再按指定位置保存并列出索引。
4. **机器产物必须可区分。** 延续既有脚本前缀与 run_id/参数哈希命名。新增实验使用独立输出身份；修正已有结果时保留父产物身份和修正来源，不手工改结果数字。不得仅为整理而修改带哈希的脚本、配置或结果。
5. **正式版本与源码对应。** MANIFEST 应列明交付文件、对应 Markdown 源和版本/日期；不要同时将两个文件标为唯一当前版。Word 格式与公式检查遵守外层 AGENTS：由用户转换 PDF，助手不得自行转换。
6. **新阶段另行分组。** 用户确认启动后，才按需建立 `docs/products/experimentN/`、`docs/delivery/experimentN/` 等对应实验目录；不要预建空目录或把新阶段材料继续塞入 stage1。共享协议、公共代码和指南继续维护原位置，不整套复制工程。
7. **路径书写一致。** 正文中的代码样式路径以项目根目录为基准；Markdown 可点击链接按所在文件使用相对路径。移动文件时同步检查入链和出链，不只修改文件所在目录。

### 10.3 DS 每次交付前的结构自检

- **本地已启用硬检查**：`qes/tools/check_project.py` + `.git/hooks/pre-commit`。提交前自动检查根目录散落文件、docs 分组、Markdown 链接、scripts 登记、MANIFEST、禁止提交路径；失败则阻止提交。
  - 手动运行：`python qes/tools/check_project.py`；
  - 解释器可用环境变量 `DES_QE_PYTHON` 指定；钩子默认尝试本机 `des_qe_ds`，回退 `des_qe314`。
  - 注意：DSH 沙箱内 git 钩子可能因 `sh` 管道被拦而无法启动；此时用 `git commit --no-verify` 提交，并在普通终端手动跑一次检查，不能跳过检查本身。
- 新建前：查看当前目录、`git status`、相关 README 和目标同名文件，确认没有覆盖用户文件或其他人的修改。
- 文档变更：同步 `docs/README.md`；指南、分析与正式报告按 10.1 分开；历史检查点状态不要冒充当前验收状态。
- 脚本、配置、结果变更：DS 同步对应的 `qes/scripts/README.md`、`qes/configs/README.md`、`qes/results_middle/reports/README.md` 和必要索引，并按 §5.2 向 Codex 报告变化；项目根 `README.md`、项目内 `AGENTS.md` 与 `docs/STRUCTURE.md` 由 Codex 核验后更新。
- 正式交付变更：同步所在阶段的 MANIFEST，核对源码与交付版对应关系；不要把过程说明写入正式报告正文。
- 结构变更、移动或更名：DS 先向 Codex 提交旧路径→新路径及引用、哈希和实验身份影响，审核通过后再操作；冻结文件原则上不搬动。确需移动时记录迁移关系并核对前后哈希，不以重跑实验掩盖结构变化。
- 完成前：检查本地链接、命名和根目录是否新增杂项；确认 `.gitignore` 没有误隐藏唯一需要交付的文件，也没有将原始数据或临时缓存带入提交。
- 说明本轮新增/移动/修改了哪些文件、是否改变实验内容、是否运行了验证。纯文档与目录说明修改不要求训练、扫描或批量重算；不得将历史测试数量说成本轮实测。
- 本地完成后默认不上传；提交与推送仍遵守第 11 节。删除、覆盖或清理材料需有相应授权，不能因目录整理自行丢弃历史证据。

## 11. 本地优先与上传授权（硬规则）

- **所有改动先在本地完成**：编辑、运行、校验、`git commit` 都在工作区进行，默认不联网、不写远端。
- **任何"上云"动作都必须先获得用户明确请求或逐次批准**，包括但不限于：
  `git push`（含 `--force`）、修改/创建远程仓库、上传文件、发布 release、
  调用外部 API 写入、把数据或产物传到云端。
- 本地 `git commit` **不构成**上传授权；可以提交，不可以自动推送。
- 用户拒绝过一次的推送**不要重试**；等用户明确同意，或让用户自己在普通终端执行。
- 用户明确说"推送/覆盖上传"后，执行前仍需确认：目标仓库 URL、目标分支、是否 force。
- 若需要联网操作（如查文档、装包），同样先说明理由并取得同意；不得静默联网。

