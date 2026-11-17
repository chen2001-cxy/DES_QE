# AGENTS.md — 项目运行与依赖约定

本文件是给后续所有 agent / 协作者的硬约定，优先级高于各脚本里的示例命令。
**第一阶段（截至 11-15）已收尾**，项目当前状态见第 0 节。

## DS 与 Codex 的代码协作分工（硬规则）

- **DS 负责代码实施**：项目代码的新增、修改、修复、重构和性能优化，以及相应配置、测试和运行脚本的调整，均由 DS 完成。
- **Codex 只负责审核和建议**：Codex 以静态代码审查、性能瓶颈判断、协议一致性检查、结果与产物核验为主，输出问题、风险、优化方向和验收意见。
- Codex 不得因发现代码问题而直接修改代码，也不得代替 DS 实施性能优化；应先把可定位、可执行的修改要求交给 DS，再审核 DS 的修正结果。
- 只有用户在当次任务中**明确要求 Codex 直接修改代码**时，Codex 才可写入代码文件；该授权仅适用于当次明确指定的范围，不能沿用到后续任务。
- 在 DS 尚未完成或仍在编辑代码时，Codex 应暂停正式审核，避免基于中间版本形成失效结论或与 DS 发生并行写入冲突。

## 0. 当前状态（2026-11-16）

| 项 | 状态 |
| --- | --- |
| 阶段 | 第一阶段完成，交付物在 `deliverables/stage1/` |
| 第二阶段 | **F-6 正式通过（2026-11-16）**；**实验一已冻结（2026-11-17，tag `experiment1-complete-2026-11-17`）**：实验一 G-3R 通过；高阶与 Deep Sets 已补跑并修正身份/样本数/日期映射，结果见 `docs/experiment1/results/IntelLab结果.md`：200 组合完整网格（`trial=false`）、四档 `04` 与 6 日块 10,000 次 bootstrap 已完成；基线见 `docs/experiment1/results/IntelLab结果.md`。C′ 为开发期划分：训练 02-29–03-12、验证 03-13–16、评估 03-17–22；温度单位 °C、坐标 m、边权为传输概率。**量子相关模块暂停**：计划 11-23 之后先做参考文献、电路设计与信息保存方式调研；E 暂停于 E-1 |
| 代码 | `src/qe/` 公共模块（含 `intel_lab.py`）；`scripts/01–08` 主链与分析；`09/10/10b/11` 方案 C 与池内对照；`12` 可加性核验；`02` 支持 `dataset: intel_lab` |
| 方案 C | 首轮（C0–C2）已完成：集合模型未显示稳定的选择优势；见 `docs/stage1/29-第一阶段整体实验报告.md` 第 5 节 |
| 数据 | `data_processed/metr_la_v2/` 已重建（配置 `f0603f42…`、参数 `cd5bfabf…`、数据 `06eab3e7…`） |
| 第三数据集 | Intel Lab 原始文件在 `data/intel_lab/`（已忽略、不入库）；G-1~G-3 已生成 `data_processed/intel_lab_v1/`（52 节点、6624 步）；G-3 为 200 组合、四档、6 日块 bootstrap |
| 主线运行 | `full_06eab3e7_f0603f42_cd5bfabf`（52 条、104 个文件） |
| 统计 | 第一阶段 12 个主对比 Holm 后**全部 p < 0.05**（修正后最大 0.042，见 `docs/stage2/日块Bootstrap勘误_2026-11-16.md`）；`06` 自校验通过 |
| 测试 | **126 passed + 2 skipped**（统一环境 `des_qe_ds`；含 PEMS-BAY 划分、预算、计时、试跑保护、日块重采样、可加性、等价排序与自然日测试） |
| 文档 | 根目录 6 篇、`guides/` 2 篇、`stage1/` 1 篇；`experiment1/` 7 篇（当前入口）；`stage2/` 历史；`exploration/` 2 篇；`assets/` 说明 |
| 仓库 | `https://github.com/chen2001-cxy/DES_QE`；已推送过基线，后续本地提交默认不推送（见第 11 节） |

**不要再做的事**：重跑全量实验、恢复 `raw`/`interval_normalized` 分支、重建 `docs/18`/`docs/19`、
恢复已清理的历史过程文档。

## 1. 运行环境

| 项目 | 值 |
| --- | --- |
| conda 环境 | **统一使用 `des_qe_ds`**（含 PyTorch）；历史环境 `des_qe314` 仅归档，不再维护 |
| Python | 3.14.7 |
| 计算设备 | 默认 CPU；方案 C 训练/推理按 `--device cuda` 启用 GPU，其余 NumPy/SciPy 计算仍在 CPU |
| GPU | RTX 5060 Laptop，8151 MiB，sm_120；torch 2.15.0+cu132 |
| 依赖清单 | 核心 `requirements.txt`；`requirements-ds.txt` 通过 `-r requirements.txt` 加 torch，不重复钉版本 |

```powershell
conda activate des_qe_ds
$env:PYTHONIOENCODING = 'utf-8'
python scripts/06_bootstrap_stats.py        # 例：直接跑主链脚本
```

⚠️ Windows 上未激活环境时不要用裸 `python`：PATH 里的 `python.exe` 可能是 Microsoft Store 占位符。
不激活时可用 `D:\anaconda3\envs\des_qe_ds\python.exe` 显式指定。

## 2. 依赖管理（硬规则）

**动笔写新代码之前，先判断它是否需要当前环境没有的包。如果需要，停下来告诉用户，不要自己装。**

提需求时一次性说明四件事：包名与用途、为什么现有依赖不够、安装命令、不装的替代方案。
用户装好并确认后，再继续写代码 / 跑实验：核心依赖改 `requirements.txt`；仅 torch 相关改 `requirements-ds.txt`。

**禁止**：自行 `pip install` / `conda install` / `conda create`；脚本里自动装包；
静默换实现；为绕开缺包而降低实验口径。

**统一环境 `des_qe_ds` 已包含**：numpy、pandas、scipy、h5py、PyYAML、pytest、torch。
不要再新建第二个环境来"保护"实验；隔离需求用分支/产物命名解决，不靠环境。

## 3. 当前依赖（2026-11-14 核对，环境 `des_qe_ds`）

| 包 | 版本 | 用途 |
| --- | --- | --- |
| numpy | 2.5.4 | 全部数组运算 |
| pandas | 3.1.0 | CSV / 时间索引（**不要用 `pandas.read_hdf`**，见下） |
| h5py | 3.16.0 | 读 `data/metr-la.h5`、`pems-bay.h5` |
| scipy | 1.18.1 | 稀疏矩阵、连通分量 |
| PyYAML | 6.0.3 | 读 `configs/*.yaml` |
| pytest | 9.2.0 | 测试 |
| torch | 2.15.0+cu132 | 方案 C（Deep Sets），CPU/GPU 均可 |

校验：

```powershell
D:\anaconda3\envs\des_qe_ds\python.exe -c "import numpy,pandas,h5py,scipy,yaml,pytest,torch;print(numpy.__version__,pandas.__version__,h5py.__version__,scipy.__version__,yaml.__version__,pytest.__version__,torch.__version__)"
```

### 3.1 三方同步规则（硬规则）

任何依赖变更必须**同时**改三处：环境本身、本节表格、`requirements.txt`（核心）与 `requirements-ds.txt`（只含 `-r requirements.txt` 与 torch；`==` 钉死，不写区间）。
不一致时以实际环境为准，立即回改另两处。

### 3.2 历史环境与统一记录

| 项 | 历史 `des_qe314` | 当前 `des_qe_ds` |
| --- | --- | --- |
| Python | 3.14.10 | 3.14.7 |
| numpy / pandas / scipy / h5py / PyYAML | 2.5.4 / 3.1.0 / 1.18.1 / 3.16.0 / 6.0.3 | 完全一致 |
| pytest | 9.1.1 | 9.2.0 |
| torch | 无 | 2.15.0+cu132 |

- 第一阶段历史结果由 `des_qe314` 实际运行，**该事实不修改**；版本清单见 `docs/assets/env/des_qe314_conda_export.txt`；
- 迁移验证（测试 + 冒烟数值对照）与迁移清单见 `docs/guides/22-环境统一与迁移记录.md`；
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
- 第二阶段**当前范围**：A–D 与 F-1~F-5 已完成；E 暂停在 E-1；**F-6 正式通过（2026-11-16）**。**G 系列**：G-0 通过（C′ 冻结），**G-3R 通过、Intel Lab 实验一关闭**：结论限定 6 个开发期日期；α=0 下评价的是变异性—陈旧度排序，不是图结构动态选择。**量子模块暂不启动**：计划 11-23 之后先完成参考文献、电路设计与信息保存方式调研，再来定方向。
- 执行顺序：**每完成一步就停下**，交用户与 GPT 验证后再进入下一步。
- 早先越界的 11.13 尝试在 `scratch/11.13_attempt/`，其代码与数字**不得恢复或引用**。
- 每个数据协议 / 重建器 / 选择策略选择都要在 `docs/03` 登记为可回滚分叉。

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

## 5.2 代码更新必须同步入口文档（硬规则）

- 任何代码、配置、脚本、测试或目录结构的改动，**必须在同一次提交里**同步更新 `AGENTS.md` 与 `README.md`。
- 同步内容至少包括：新增/删除的脚本与模块、命令接口、产物路径、测试数量、当前状态与哈希。
- 只改代码不改这两份入口文档，视为未完成；提交前检查 `git status` 是否同时包含代码与两个入口文档。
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
配置加开关 → 同数据同评价各跑一遍 → 写差异表 → 证据定主线 → 另一条登记进 `docs/03` 作消融。
如果差异小于噪声，就写"当前数据无法区分"，不要假装选出更优。

> 注意：阶段收尾时**已删除**探性的变异性分支（`raw` / `interval_normalized`）与 `04b` 脚本，
> 因为问题定义未登记它们。新增分支前先确认用户与问题定义允许。

## 8. GitHub 工程结构

### 8.1 需要提交

```text
DES_QE/
├─ README.md  AGENTS.md  requirements.txt  requirements-ds.txt  pytest.ini  .gitignore
├─ experiments/            # 实验身份：exp1_dynamic_sensor_selection/（README、MANIFEST、REPRODUCE）
├─ configs/                # 17 个 YAML（含 5 个 Intel Lab 配置）+ README
├─ docs/                   # 00/01/02/03/09 + STRUCTURE.md；guides/、stage1/、stage2/、assets/
├─ reports/                # 当前结果与缓存（JSON/CSV/NPZ）+ README；METR-LA 与 PEMS-BAY 结果按前缀区分
├─ scripts/                # 主链 01–06 + 分析 07 / 07b / 08 + 方案 C 09 / 10 / 10b / 11 + 可加性核验 12
├─ tools/                  # md_to_docx.py、check_project.py
├─ src/qe/                 # 库代码
├─ tests/                  # 126 个测试
├─ deliverables/stage1/    # DOCX + PDF + MANIFEST
├─ deliverables/experiment1/ # 实验一唯一正式交付（DOCX + MANIFEST；PDF 待转换）
├─ deliverables/stage2/    # 历史两数据集报告
├─ docs/experiment1/       # 当前实验一入口（索引、协议、报告、results、audits）
├─ docs/exploration/       # 未冻结探索材料
└─ data_processed/README.md + metr_la_v2 + pems_bay_v2 + intel_lab_v1
```

### 8.2 不提交

| 路径 | 原因 |
| --- | --- |
| `data/*.h5`、`data/sensor_graph/*` | 原始数据 ~192 MB |
| `data/intel_lab/` | 外部原始数据 34 MB；已加入 `.gitignore`，不得手工加入提交 |
| `data_processed/metr_la/**`（v1 对照） | 旧协议，体积大 |
| `data_processed/pems_bay_v2/**` | 第二阶段 PEMS-BAY 产物，78 MB；单独目录、暂不入库 |
| `scratch/` | 越界尝试留档 |
| `__pycache__/`、`.pytest_cache/`、`pytest-cache-files-*/`、`tmp/` | 缓存与临时 |
| `.idea/` | IDE 配置 |

### 8.3 上传检查清单

1. `git status` 干净，且不出现 `data/`、`data_processed/`（README 与 v2 产物除外）、`scratch/`、缓存；
2. `docs/00-索引.md` 的分组、链接与实际目录一致；
3. `pytest -q -p no:cacheprovider` 为 126 passed + 2 skipped；
4. 文档中无本机绝对路径（统一 `conda run -n <你的环境名> python`）。

### 8.4 推送

仓库已推送到 `https://github.com/chen2001-cxy/DES_QE`（`main`）。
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
   `git push https://<token>@github.com/chen2001-cxy/DES_QE.git main`。令牌只从环境变量读取，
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
- `docs/stage1/` 只保留 29 号整体报告源码（阶段内分析记录已并入）；`docs/guides/` 保存 20/21 阅读指南与 22/23/24 环境与交接记录。20 已包含项目总流程、动态选点单步流程、高阶探索与集合学习关系三张 Mermaid 图；流程有变时同步维护。
- `reports/README.md` 只列当前结果；不要再建 `archive/`。
- 总流程图 PNG 位于 `docs/assets/stage1/DES_QE_项目总流程.png`，与项目导读中的总流程对应；流程调整时同步图片与 Mermaid 源。
- 第一阶段交付物只放 `deliverables/stage1/`，不要把根 README、AGENTS、requirements 复制进去；该目录自己的 MANIFEST 是交付清单，应保留。

### 10.1 阶段收尾后的目录规范（2026-11-13）

本节是 DS 后续新增、修改和归档文件时的放置规则。先按用途确定位置，再创建文件；不得先散落到根目录、等阶段结束再集中清理。用户当次明确指定位置时，以用户要求为准。

总入口为根 `README.md`；文档入口为 `docs/00-索引.md`；本次迁移清单及整理前基线见 `docs/STRUCTURE.md`。现有分组已经完成，不需要再次搬动实验代码或结果。

| 文件用途 | 应放位置 | 约束 |
| --- | --- | --- |
| 项目入口、协作规则、依赖与版本管理配置 | 项目根目录 | 只保留 README、AGENTS、requirements、pytest 与 Git 配置等入口；不放报告、图片、数据或一次性脚本 |
| 数据协议、重建器与分析配置 | `configs/` | 当前 9 个配置、2 个 v1 对照、3 个 PEMS 分析配置、5 个 Intel Lab 配置，共 17 个 YAML；按 `configs/README.md` 分类 |
| 用户项目的可复用实现 | `src/qe/` | 按功能组织模块，不把实验启动逻辑、报告和结果放进去 |
| 实验运行入口 | `scripts/` | 既有 01–12 及 07b/10b 保留；新增入口登记到 `scripts/README.md`，先检查是否可复用已有入口 |
| 测试 | `tests/` | 使用 `test_*.py`，覆盖实际生产流程；不把测试输出放根目录 |
| 文档生成等辅助工具 | `tools/` | 与实验入口分开；一次性调试脚本放 `tmp/`，不要混入正式工具 |
| 原始数据 | `data/` | 保留来源与只读使用方式；原始论文、官方复现代码应放外层项目的“参考文献/”，不放本仓库 |
| 处理后数据、冻结参数、运行轨迹 | `data_processed/` | 沿用现有数据集及 runs 层级，不改变主线文件名和哈希身份 |
| 机器可读结果与必要缓存 | `reports/` | JSON/CSV/NPZ 按 `reports/README.md` 分组；不放人工报告、Word/PDF 或临时截图 |
| 长期协议与台账 | `docs/` 根目录 | 保留 00 索引、01 核验、02 交接、03 决策、09 台账及 STRUCTURE；不要将每次回复都新增到此层 |
| 项目介绍与代码阅读指南 | `docs/guides/` | 当前为 20、21；同主题优先维护原文档，避免另造重复入口 |
| 第一阶段报告源码 | `docs/stage1/` | 只保留 29 号整体报告；历史分析已并入，不再单列 |
| 第二阶段协议与准备记录 | `docs/stage2/` | 草稿用 `主题_草稿_YYYY-MM-DD.md`；定稿去掉草稿后缀并同步索引；不把新阶段材料塞进 `stage1/` |
| 正式 Word/PDF 等交付文件 | `deliverables/experiment1/`、`deliverables/stage1/` | 各阶段只保留报告与清单；stage2 的 DOCX 由 Markdown 生成，PDF 由用户转换；不混入缓存、审核对话和工具脚本 |
| 需要保留的图片、截图 | `docs/assets/` | 按用途分组；`review/_boost.png` 为历史沟通截图，不是实验结果 |
| 短期调试、裁图、临时输出 | `tmp/`（需要时创建） | 已忽略，不作为唯一证据来源；验收所需产物应转入正式位置并登记 |
| 既有历史尝试 | `scratch/` | 本地留档，不恢复为当前主线，不引用其中作废结果；也不作为新文件的默认收纳处 |

说明：`reports/` 是机器结果，`docs/stage1/` 是可读说明与报告源码，`deliverables/stage1/` 是正式交付版。三者按用途关联，不复制出三套同类文件。

### 10.2 命名、版本与后续阶段

1. **保留现有编号。** 不为让编号连续重命名 01–29 文档或 01–11 脚本；历史讨论和索引依赖这些编号。新增前先查重，再使用未占用编号与具体主题。
2. **避免模糊文件名。** 不新增“最终版2”“最新”“新建文档”等文件。新报告草稿采用“主题_草稿_YYYY-MM-DD.md”，确认后在索引中标明当前版本；正式交付文件按用户要求另存，不擅自覆盖。
3. **过程记录归入所属阶段。** 只在用户要求或确有溯源价值时新建独立记录，使用“YYYY-MM-DD_主题_审核记录.md”等明确名称。同一检查点的简短进度优先追加状态台账，不每轮制造一份重复总结。旧稿默认通过 Git 追溯，不自行重建已清理的 history/archive；用户要求保留独立历史副本时再按指定位置保存并列出索引。
4. **机器产物必须可区分。** 延续既有脚本前缀与 run_id/参数哈希命名。新增实验使用独立输出身份；修正已有结果时保留父产物身份和修正来源，不手工改结果数字。不得仅为整理而修改带哈希的脚本、配置或结果。
5. **正式版本与源码对应。** MANIFEST 应列明交付文件、对应 Markdown 源和版本/日期；不要同时将两个文件标为唯一当前版。Word 格式与公式检查遵守外层 AGENTS：由用户转换 PDF，助手不得自行转换。
6. **新阶段另行分组。** 用户确认启动后，才按需建立 `docs/stage2/`、`deliverables/stage2/` 等对应阶段目录；不要预建空目录或把新阶段材料继续塞入 stage1。共享协议、公共代码和指南继续维护原位置，不整套复制工程。
7. **路径书写一致。** 正文中的代码样式路径以项目根目录为基准；Markdown 可点击链接按所在文件使用相对路径。移动文件时同步检查入链和出链，不只修改文件所在目录。

### 10.3 DS 每次交付前的结构自检

- **本地已启用硬检查**：`tools/check_project.py` + `.git/hooks/pre-commit`。提交前自动检查根目录散落文件、docs 分组、Markdown 链接、scripts 登记、MANIFEST、禁止提交路径；失败则阻止提交。
  - 手动运行：`python tools/check_project.py`；
  - 解释器可用环境变量 `DES_QE_PYTHON` 指定；钩子默认尝试本机 `des_qe_ds`，回退 `des_qe314`。
  - 注意：DSH 沙箱内 git 钩子可能因 `sh` 管道被拦而无法启动；此时用 `git commit --no-verify` 提交，并在普通终端手动跑一次检查，不能跳过检查本身。
- 新建前：查看当前目录、`git status`、相关 README 和目标同名文件，确认没有覆盖用户文件或其他人的修改。
- 文档变更：同步 `docs/00-索引.md`；指南、分析与正式报告按 10.1 分开；历史检查点状态不要冒充当前验收状态。
- 脚本、配置、结果变更：同步对应的 `scripts/README.md`、`configs/README.md`、`reports/README.md`；代码/目录调整仍按 §5.2 同步根 README 与 AGENTS。
- 正式交付变更：同步所在阶段的 MANIFEST，核对源码与交付版对应关系；不要把过程说明写入正式报告正文。
- 移动或更名：先列出旧路径→新路径，核对引用后再操作；冻结文件原则上不搬动。确需移动时记录迁移关系并核对前后哈希，不以重跑实验掩盖结构变化。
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

