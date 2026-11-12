# AGENTS.md — 项目运行与依赖约定

本文件是给后续所有 agent / 协作者的硬约定，优先级高于各脚本里的示例命令。

## 1. 运行环境（固定，不要换）

| 项目 | 值 |
| --- | --- |
| conda 环境 | 任意名（装 `requirements.txt` 即可） |
| 解释器 | `conda run -n <你的环境名> python`（或激活后直接用 `python`） |
| Python | 3.14.10 |

**本项目所有脚本、测试与后续实验都必须在这个环境里运行。**
不要用 base 或其他环境跑本项目代码：`data_processed/metr_la/dataset_meta.json`
记录的环境指纹是 `3.14.10 / numpy 2.5.4 / pandas 3.1.0`，换环境会破坏结果溯源。

运行方式二选一：

```powershell
# 方式 A：不激活，直接指定环境（推荐，脚本/CI 友好）
conda run -n <你的环境名> python scripts/01_check_data.py --dataset metr-la

# 方式 B：激活后运行（中文输出建议先设编码）
conda activate <你的环境名>
$env:PYTHONIOENCODING = 'utf-8'
python scripts/02_build_dataset.py --force
```

⚠️ **Windows 上未激活环境时不要用裸 `python`**：PATH 里的 `python.exe` 可能是 Microsoft Store 占位符。

## 2. 依赖管理（硬规则）

**动笔写新代码之前，先判断它是否需要当前环境没有的包。如果需要，停下来告诉用户，不要自己装。**

提需求时必须一次性说明四件事：

1. **包名 + 用途**：哪个脚本、哪个功能要用它；
2. **为什么现有依赖不够**：优先考虑标准库或已装的 numpy / pandas / scipy / h5py 能否替代；
3. **安装命令**：conda 优先，写明频道（这个环境的包来自 defaults 频道，见第 3 节）；
4. **不装的替代方案**：能不能降级实现、代价是什么。

用户装好并确认后，再继续写代码 / 跑实验，并把新依赖补进 `requirements.txt`。

**禁止**：

- 自行执行 `pip install` / `conda install` / `conda create`；
- 在脚本里用 `subprocess` 装包，或 import 失败时自动安装；
- 静默换实现（例如偷偷改用另一个库）而不告知；
- 为了绕开缺包而修改既有产物或降低实验口径。

## 3. 当前已装依赖（2026-11-11 核对）

| 包 | 版本 | 用途 |
| --- | --- | --- |
| numpy | 2.5.4 | 全部数组运算 |
| pandas | 3.1.0 | CSV / 时间索引（**不要用 `pandas.read_hdf`**，见下） |
| h5py | 3.16.0 | 读 `data/metr-la.h5`、`pems-bay.h5` |
| scipy | 1.18.1 | 稀疏矩阵、连通分量 |
| PyYAML | 6.0.3 | 读 `configs/*.yaml` |
| pytest | 9.1.1 | 测试 |

校验一条命令是否齐全：

```powershell
conda run -n <你的环境名> python -c "import numpy,pandas,h5py,scipy,yaml,pytest;print(numpy.__version__,pandas.__version__,h5py.__version__,scipy.__version__,yaml.__version__,pytest.__version__)"
```

**当前不需要**：torch、qiskit、tables/PyTables、matplotlib、networkx。
（后续阶段若要引入 PQC、画图或 GNN，属于第 2 节的"新包需求"，必须先问。）

### 3.1 三方同步规则（硬规则）

任何依赖变更（新增、删除、升级、降级）都必须**同时**改三处，缺一不可：

1. **环境本身**：由用户执行安装；agent 只提供命令，不代跑（见第 2 节）；
2. **本文件第 3 节的表格**：包名、精确版本、用途；
3. **`requirements.txt`**：用 `==` 钉死精确版本，**不写 `>=` / `~=` 区间**。

改完后用下面的命令核对，输出必须与本文件第 3 节的表格**逐个相等**：

```powershell
conda run -n <你的环境名> python -c "import numpy,pandas,h5py,scipy,yaml,pytest;print(f'numpy=={numpy.__version__} pandas=={pandas.__version__} h5py=={h5py.__version__} scipy=={scipy.__version__} PyYAML=={yaml.__version__} pytest=={pytest.__version__}')"
```

不一致时以**实际环境**为准，并立即回改本文件与 `requirements.txt`；不得只改一处就继续实验。
升级依赖属于"换实验条件"，要按第 5 节的分叉登记要求留痕（改了什么、为什么、影响哪些数字）。

## 4. 一个容易踩的坑

`metr-la.h5`、`pems-bay.h5` 由 pandas 0.15 时代写出，**不能用 `pandas.read_hdf` 读**（现代 pandas 会抛
`TypeError: a bytes-like object is required, not 'str'`）。`src/qe/io.py` 已按 HDF5 固定格式
（`axis0` / `axis1` / `block0_values`）直读。不要通过降级 pandas 或安装 `tables` 来"修复"它。

## 5. 项目进度门闸

- **第一阶段（截至 11-15）交付已完成**：可运行基线代码、第一组实验结果、数据协议与复现说明均已落盘；
  正式结果见 `docs/18-第一组实验结果.md`，交付包在 `deliverables/stage1/`；测试本地 54 passed，干净克隆 52 passed + 2 skipped。
- 组合效用只作**初步证据**（9 个局部池、0–3 个被选节点、τ=0.1），**不得**写成"高阶互补不存在"；
  严格验证与池规模/τ 敏感性属第二阶段（11/16 起）。现有 `reports/archive/05_combination_utility_full_*.json`
  由旧池定义脚本生成，第二阶段用新脚本重跑后替换。
- 接下来的工作按第二阶段计划：定量分析三节点及以上组合效用 → 经典高阶效用模型 →
  4–6 比特 PQC V1 → 纠缠/非纠缠与容量匹配经典对照。
  **以上均为第二阶段/后续内容，不纳入 11-15 第一阶段交付，也不作为当前验收条件。**
- 执行顺序以该规划为准：**每完成一步就停下**，交用户与 GPT 验证后再进入下一步，不要一次性把后面几步都做完。
- 早先越界的 11.13 尝试归档在 `scratch/11.13_attempt/`，其中的代码与数字**未经批准不得恢复或引用**。
- 涉及数据协议 / 重建器 / 选择策略的每个选择，都要在文档里登记成"可回滚的分叉"（备选、当前、证据、回滚命令）。

## 6. 运行报告约定

每次运行脚本后，在回复里报告该步骤的**耗时**与关键中间量，让用户能判断"正常慢"还是"卡住"：

- 单条命令：给出实测秒数（脚本自带计时，或 PowerShell `Measure-Command`）；
- 整批实验：给出总耗时、单次平均、最慢的一档；
- 某步比历史慢一倍以上时，先查线程数/环境，再继续，不要静默等待。

## 7. 分叉优先：两种方案都说得通时，先并行试，再选

不要在没有证据时二选一。遇到真正含糊的选择（评价口径、标准化、时间先验、贪心权重、输出策略等）：

1. 在配置里加开关，让两条分支都能跑；
2. 用**同一份数据、同一套评价、同一预算**各跑一遍；
3. 把差异写成可比较的表（不只看均值，也看最差档、稳定性、成本）；
4. 用证据定主线，另一条保留为消融/对照，并登记进 `docs/03`；
5. 如果两条差异小于噪声（例如小于种子标准差），就写"当前数据无法区分"，不要假装选出了更优。

只有在"差异可能改变结论"时才开分叉，纯实现细节不必。

## 8. GitHub 工程结构

上传前按下面的结构与取舍执行；**不要**把原始数据或大体积产物提交进仓库。

### 8.1 需要提交

```text
DES_QE/
├─ README.md               # 项目定位、进度、快速开始、边界声明
├─ AGENTS.md               # 本文件：环境、依赖、门闸、仓库结构
├─ requirements.txt        # 精确钉死的依赖版本
├─ pytest.ini              # testpaths = tests，避免误收集归档
├─ .gitignore
├─ configs/                # 5 个 YAML + README（主协议/主实验/分析/v1 对照）
├─ docs/                   # 8 篇当前文档（00 01 02 03 09 15 18 19）；history/ 14 篇留档
├─ reports/                # 当前结果 + archive/（作废/被替代）
├─ scripts/                # 实验主链 01–06
├─ tools/                  # md_to_docx.py 等辅助工具
├─ src/qe/                 # 库代码（io/graph/splits/recon/select/metrics/registry…）
├─ tests/                  # 54 个测试
└─ deliverables/stage1/    # 最终 DOCX + PDF + MANIFEST
```

`data_processed/metr_la_v2/` 的数组、元数据、`runs/recon_fit/{params.json,climatology.npy}`
与主线运行 `runs/baselines/full_06eab3e7_1230a740_cbb8527f/` **随仓库提交**（合计约 44 MB），
保证下载后装好环境即可直接跑 `06`、`05 --smoke` 与测试；只有 v1 对照、旧运行与消融轨迹不提交。

### 8.2 不提交

| 路径 | 原因 | 处理 |
| --- | --- | --- |
| `data/*.h5`、`data/sensor_graph/*.pkl`、`*.csv` | 原始数据 ~192 MB，外部公开可下载 | 已在 `.gitignore` |
| `data_processed/metr_la/**`（v1 对照） | 旧协议，体积大 | 忽略 |
| `data_processed/metr_la_v2/runs/baselines/{full_466e81c9…, full_06eab3e7_fe25…, full_rawablation…}/**` | 旧参数/旧运行/消融轨迹 | 忽略 |
| `data_processed/metr_la_v2/runs/recon_fit/history/**` | 旧参数归档 | 忽略 |
| `data_processed/metr_la_v2/runs/baselines/*.{npz,json}`（根下散落文件） | 早期单档试跑 | 忽略 |
| `scratch/` | 已废弃的越界尝试，仅供本地审计 | 忽略；如需公开，先确认不含误引用 |
| `__pycache__/`、`.pytest_cache/`、`pytest-cache-files-*/` | 缓存 | 已忽略 |
| `.idea/`、`tmp/` | IDE 配置与临时目录 | 忽略 |

### 8.3 首次上传检查清单

1. `git status` 中**不出现** `data/*.h5`、`data/sensor_graph/*`、v1 对照、旧运行/消融轨迹、`scratch/`、缓存；
2. `README.md` 的快速开始用固定 conda 环境（`conda activate <你的环境名>` 或 `conda run -n <你的环境名> python`）；
3. `docs/00-索引.md` 与 `docs/` 实际文件一致；
4. `reports/README.md` 标明哪些结果是当前、哪些是 legacy/superseded；
5. `pytest -q -p no:cacheprovider`：本地含 v1 对照时 54 passed；仅仓库内容时 52 passed + 2 skipped；
6. 提交前确认文档中没有硬编码的本机绝对路径（统一用 `conda run -n <你的环境名> python`）；

### 8.4 建议命令

仓库已初始化并推送到 `https://github.com/chen2001-cxy/QES_QE`（默认分支 `main`）。
后续更新：

```powershell
git add -A
git commit -m "描述这次改动"
git push
```

首次推送时若遇到 `couldn't create signal pipe`，说明当前 shell 被沙箱限制，需在普通 PowerShell 中执行。
原始 h5 与 v1 对照不随仓库发布；需要重建数据时自行下载 METR-LA 放入 `data/`。
