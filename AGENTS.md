# AGENTS.md — 项目运行与依赖约定

本文件是给后续所有 agent / 协作者的硬约定，优先级高于各脚本里的示例命令。
**第一阶段（截至 11-15）已收尾**，项目当前状态见第 0 节。

## DS 与 Codex 的代码协作分工（硬规则）

- **DS 负责代码实施**：项目代码的新增、修改、修复、重构和性能优化，以及相应配置、测试和运行脚本的调整，均由 DS 完成。
- **Codex 只负责审核和建议**：Codex 以静态代码审查、性能瓶颈判断、协议一致性检查、结果与产物核验为主，输出问题、风险、优化方向和验收意见。
- Codex 不得因发现代码问题而直接修改代码，也不得代替 DS 实施性能优化；应先把可定位、可执行的修改要求交给 DS，再审核 DS 的修正结果。
- 只有用户在当次任务中**明确要求 Codex 直接修改代码**时，Codex 才可写入代码文件；该授权仅适用于当次明确指定的范围，不能沿用到后续任务。
- 在 DS 尚未完成或仍在编辑代码时，Codex 应暂停正式审核，避免基于中间版本形成失效结论或与 DS 发生并行写入冲突。

## 0. 当前状态（2026-11-13）

| 项 | 状态 |
| --- | --- |
| 阶段 | 第一阶段完成，交付物在 `deliverables/stage1/` |
| 代码 | `src/qe/` + `scripts/01–08`（含高阶互补与共享历史实验） |
| 方案 C | 首轮（C0–C2）修正后重跑并归档：集合模型未显示稳定的选择优势；见 `docs/history/2026-11-13_方案C首轮归档.md` |
| 数据 | `data_processed/metr_la_v2/` 已重建（配置 `f0603f42…`、参数 `cd5bfabf…`、数据 `06eab3e7…`） |
| 主线运行 | `full_06eab3e7_f0603f42_cd5bfabf`（52 条、104 个文件） |
| 统计 | 12 个主对比 Holm 后 p ≤ 7e−4；`06` 自校验通过 |
| 测试 | 主环境 **66 passed + 6 skipped**；GPU 环境 **70 passed + 2 skipped**（v1 对照因无数据跳过） |
| 文档 | `docs/` 12 篇（00 01 02 03 09 20 21 23 24 25 28 29）；15/22 已归档到 `docs/history/` |
| 仓库 | `https://github.com/chen2001-cxy/QES_QE`；已推送过基线，后续本地提交默认不推送（见第 11 节） |

**不要再做的事**：重跑全量实验、恢复 `raw`/`interval_normalized` 分支、重建 `docs/18`/`docs/19`、
把 `docs/history` 恢复回来。这些都已按问题定义清理过。

## 1. 运行环境

| 项目 | 值 |
| --- | --- |
| conda 环境 | 任意名（作者本机为 `des_qe314`）；装 `requirements.txt` 即可 |
| Python | 3.14.10 |
| 计算设备 | 主链 **纯 CPU**；方案 C 用独立 GPU 环境 `des_qe_ds`（见 §3.2） |
| GPU | 主链用不到（矩阵仅 207×207）；方案 C 才用 GPU |

```powershell
# 方式 A：不激活，直接指定环境
conda run -n <你的环境名> python scripts/01_check_data.py --dataset metr-la

# 方式 B：激活后运行
conda activate <你的环境名>
$env:PYTHONIOENCODING = 'utf-8'
python scripts/02_build_dataset.py --force
```

⚠️ Windows 上未激活环境时不要用裸 `python`：PATH 里的 `python.exe` 可能是 Microsoft Store 占位符。

## 2. 依赖管理（硬规则）

**动笔写新代码之前，先判断它是否需要当前环境没有的包。如果需要，停下来告诉用户，不要自己装。**

提需求时一次性说明四件事：包名与用途、为什么现有依赖不够、安装命令、不装的替代方案。
用户装好并确认后，再继续写代码 / 跑实验，并把新依赖补进 `requirements.txt`。

**禁止**：自行 `pip install` / `conda install` / `conda create`；脚本里自动装包；
静默换实现；为绕开缺包而降低实验口径。

**主环境 `des_qe314` 明确不需要**：torch、CUDA、qiskit、tables/PyTables、matplotlib、networkx。
方案 C 的 GPU 依赖装在同机独立环境 `des_qe_ds`（见 §3.2），不与主环境混装。

## 3. 当前已装依赖（2026-11-11 核对）

| 包 | 版本 | 用途 |
| --- | --- | --- |
| numpy | 2.5.4 | 全部数组运算 |
| pandas | 3.1.0 | CSV / 时间索引（**不要用 `pandas.read_hdf`**，见下） |
| h5py | 3.16.0 | 读 `data/metr-la.h5`、`pems-bay.h5` |
| scipy | 1.18.1 | 稀疏矩阵、连通分量 |
| PyYAML | 6.0.3 | 读 `configs/*.yaml` |
| pytest | 9.1.1 | 测试 |

校验：

```powershell
conda run -n <你的环境名> python -c "import numpy,pandas,h5py,scipy,yaml,pytest;print(numpy.__version__,pandas.__version__,h5py.__version__,scipy.__version__,yaml.__version__,pytest.__version__)"
```

### 3.1 三方同步规则（硬规则）

任何依赖变更必须**同时**改三处：环境本身、本节表格、`requirements.txt`（`==` 钉死，不写区间）。
不一致时以实际环境为准，立即回改另两处。

### 3.2 GPU 环境 `des_qe_ds`（方案 C 专用）

| 项 | 值 |
| --- | --- |
| 路径 | `D:\anaconda3\envs\des_qe_ds` |
| Python | 3.14.7 |
| torch | 2.15.0+cu132（CUDA 13.2 构建） |
| GPU | RTX 5060 Laptop，8151 MiB，capability (12, 0) = sm_120 |
| 驱动 | 621.01 |
| numpy / pandas | 2.5.4 / 3.1.0（与主环境一致） |
| scipy / PyYAML / pytest | 1.18.1 / 6.0.3 / 9.2.0 |
| h5py | 3.16.0 |
| 依赖清单 | `requirements-ds.txt` |
| 实测 | `torch.cuda.is_available()=True`；项目测试 70 passed + 2 skipped |

**隔离规则（硬规则）**：

1. 主链 `01–08`、冻结结果、正式统计只在 `des_qe314` 运行；
2. `des_qe_ds` 只用于方案 C（Deep Sets）的训练与推理，只读 `data_processed/`，不回写主链产物；
3. 两个环境不混装：`des_qe314` 不装 torch，`des_qe_ds` 不升级主链依赖；
4. 任一环境版本变化，必须同步 `requirements.txt` / `requirements-ds.txt` 与本表。

验证命令：

```powershell
D:\anaconda3\envs\des_qe_ds\python.exe -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
```

期望输出包含 `2.15.0+cu132`、`13.2`、`True`、`(12, 0)`。

## 4. 一个容易踩的坑

`metr-la.h5`、`pems-bay.h5` 由 pandas 0.15 时代写出，**不能用 `pandas.read_hdf` 读**；
`src/qe/io.py` 已按 HDF5 固定格式（`axis0` / `axis1` / `block0_values`）直读。
不要降级 pandas 或安装 `tables` 来"修复"。

## 5. 项目进度与门闸

- 第一阶段交付已完成：可运行基线、第一组结果、数据协议、复现说明；
  正式结果在 `deliverables/stage1/`，测试主环境 66 passed + 6 skipped。
- 组合效用只作**初步证据**（9 个局部池、0–3 个被选节点、τ=0.1），
  **不得**写成"高阶互补不存在"；严格验证与池规模/τ 敏感性属第二阶段。
- 第二阶段计划：三节点以上定量分析 → 经典高阶效用模型 → 4–6 比特 PQC V1 →
  纠缠/非纠缠与容量匹配经典对照。**以上不纳入 11-15 交付，也不是当前验收条件。**
- 执行顺序：**每完成一步就停下**，交用户与 GPT 验证后再进入下一步。
- 早先越界的 11.13 尝试在 `scratch/11.13_attempt/`，其代码与数字**不得恢复或引用**。
- 每个数据协议 / 重建器 / 选择策略选择都要在 `docs/03` 登记为可回滚分叉。

### 5.1 什么改动需要重跑（避免无谓等待）

| 改动 | 需要重跑 |
| --- | --- |
| `configs/metr_la_v2.yaml`（数据协议） | `02` → `03` → `04` → `06` |
| `configs/experiment_la_v2.yaml`（重建器/选择） | `03` → `04` → `06`（`04` 会先因哈希不一致拒绝） |
| `configs/combination.yaml` / `configs/high_order.yaml` | 只重跑 `05` / `07`（`07b` 只读缓存） |
| `src/qe/` 的 recon / select / metrics | 受影响的步骤 |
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
├─ configs/                # 5 个 YAML + README
├─ docs/                   # 12 篇：00 01 02 03 09 20 21 23 24 25 28 29
├─ reports/                # 当前结果（JSON/CSV）+ README
├─ scripts/                # 主链 01–06 + 分析 07 / 07b / 08 + 方案 C 09 / 10
├─ tools/                  # md_to_docx.py
├─ src/qe/                 # 库代码
├─ tests/                  # 72 个测试
├─ deliverables/stage1/    # DOCX + PDF + MANIFEST
└─ data_processed/README.md + metr_la_v2 数组/元数据 + 主线运行（约 44 MB）
```

### 8.2 不提交

| 路径 | 原因 |
| --- | --- |
| `data/*.h5`、`data/sensor_graph/*` | 原始数据 ~192 MB |
| `data_processed/metr_la/**`（v1 对照） | 旧协议，体积大 |
| `scratch/` | 越界尝试留档 |
| `__pycache__/`、`.pytest_cache/`、`pytest-cache-files-*/`、`tmp/` | 缓存与临时 |
| `.idea/` | IDE 配置 |

### 8.3 上传检查清单

1. `git status` 干净，且不出现 `data/`、`data_processed/`（README 与 v2 产物除外）、`scratch/`、缓存；
2. `docs/00-索引.md` 与 `docs/` 实际 12 篇一致；
3. `pytest -q -p no:cacheprovider` 为主环境 66 passed + 6 skipped（GPU 环境 70 passed + 2 skipped）；
4. 文档中无本机绝对路径（统一 `conda run -n <你的环境名> python`）。

### 8.4 推送

仓库已推送到 `https://github.com/chen2001-cxy/QES_QE`（`main`）。
本机沙箱内 `git push` 会因 ssh 管道被拦而失败（`couldn't create signal pipe`），
需在普通 PowerShell 中执行，或让 agent 以完整权限运行。
**推送前必须先看第 11 节：默认只本地提交，上传需用户明确授权。**

## 9. 本机沙箱与工具约束（2026-11-13 记录）

- **workspace-write 依赖固定临时目录**：`C:\Users\cxy\AppData\Local\Temp\dsh-5hp7tK`。
  该目录被清理后，沙箱后端会报 `--temp is not an existing directory`，所有命令只能走完整权限。
  处理：重新创建该目录即可；DSH 重启后若换了新名字，按报错路径创建。
- **LibreOffice 导出/渲染**需要写临时目录，在 workspace-write 下可能 `EPERM`，
  必要时用完整权限执行 `node <libreoffice-kit cli> convert/render`。
- **`tools/md_to_docx.py`** 必须显式给 `--src` 与 `--dst`（默认值已移除）。
  公式以 Cambria Math 文本呈现：尝试生成 OMML 原生公式时 LibreOffice 渲染为空白，
  因此改用文本公式；若必须原生公式对象，在 Word 中手动插入 Equation 或安装 pandoc。
- **报告排版约定**：表格设 `cantSplit` + 首行重复 + 单元格 keep-with-next；
  列表用手动编号（每节从 1 开始）；不在第一阶段报告里安排后续阶段路线。

## 10. 文档与交付物维护

- `docs/18`、`docs/19` 的 Markdown 已删除，内容只保留在 `deliverables/stage1/`；
  需要改报告时先从 git 历史取回源文件，再重新生成，不要直接改 docx 内容。
- `docs/23` 是方案 A/B 补充分析，`docs/24` 是结果整合；`docs/20` 导读、`docs/21` 阅读路线随代码更新。
- `docs/15`、`docs/22` 已归档到 `docs/history/2026-11-13_*`，不再维护；
- 方案 C 首轮（C0–C2）已归档到 `docs/history/2026-11-13_*`，代码与结果保留在 `scripts/`、`reports/`。
- `reports/README.md` 只列当前结果；不要再建 `archive/`。
- 交付物只放 `deliverables/stage1/`，不要把 README、AGENTS、requirements 复制进去。

## 11. 本地优先与上传授权（硬规则）

- **所有改动先在本地完成**：编辑、运行、校验、`git commit` 都在工作区进行，默认不联网、不写远端。
- **任何"上云"动作都必须先获得用户明确请求或逐次批准**，包括但不限于：
  `git push`（含 `--force`）、修改/创建远程仓库、上传文件、发布 release、
  调用外部 API 写入、把数据或产物传到云端。
- 本地 `git commit` **不构成**上传授权；可以提交，不可以自动推送。
- 用户拒绝过一次的推送**不要重试**；等用户明确同意，或让用户自己在普通终端执行。
- 用户明确说"推送/覆盖上传"后，执行前仍需确认：目标仓库 URL、目标分支、是否 force。
- 若需要联网操作（如查文档、装包），同样先说明理由并取得同意；不得静默联网。

