# QK-I2 完整 QK-0 运行链（已执行）

> 状态：运行链实现、dry-run 和合成数据集成测试通过；完整 512/256/128 计算已执行，结果见 `14-QK-0结果审核.md`。

## 1. 本轮范围

实现完整 QK-0 运行链：

```text
scripts/experiment2/16_run_qk0_full.py
```

命令：

```powershell
python scripts/experiment2/16_run_qk0_full.py --dry-run
python scripts/experiment2/16_run_qk0_full.py --run
```

- 默认 dry-run：只校验身份、索引、核列表、λ 网格、调用数和输出路径；
- `--run`：执行完整 QK-0；
- `--dry-run`、`--run`、`--rebuild-index` 三者互斥；
- `--rebuild-index` 只重建索引；
- dry-run 不写文件；
- 输出目录已存在时拒绝运行，不覆盖。

## 2. 身份校验

正式运行前核对：

- 配置 SHA-256；
- 实际缓存与配置中的 `cache_sha256` 必须一致，否则拒绝；
- 固定索引计数 512/256/128/9/0；
- 索引 `orders=[1,2,3]`；
- 代码身份：脚本、`kernel.py`、`qk0.py`、`experiment.py`。

`run_id` 由以下内容共同决定：

```text
config + cache + index + code_identity
```

代码修正后不会沿用旧目录名。

## 3. 固定数据与索引

| 项 | 值 |
| --- | ---: |
| 训练样本 | 512 |
| 验证样本 | 256 |
| landmarks | 128 |
| 验证上下文 | 9 |
| 评价上下文 | 0 |
| 抽样阶数 | k=1/2/3 |
| 每量子核调用数 | 351,360 |

五种核共用同一索引、训练/验证样本、landmarks 和 RBF `gamma`。

## 4. 选参

- λ 网格：`0.001, 0.01, 0.1, 1.0, 10.0`；
- 每个核的核矩阵只计算一次；
- 所有 λ 复用同一组核块；
- 只在 9 个验证上下文上选择：
  1. k=1/2/3 平均选择遗憾；
  2. 并列时比较 256 个验证样本 MAE；
  3. 再按 λ 预设顺序。
- 评价段不参与任何选择。

## 5. 核诊断

每个核输出：

- `K_mm` 非对角均值/标准差；
- 对角线均值；
- 最小特征值；
- 加 jitter 后的条件数；
- 基于 Nyström 特征 \(G=\Phi_c^\top\Phi_c\) 的降序有效秩（95% 方差）；
- 中心化 KTA：
  \[
  \frac{\|\Phi_c^\top y_c\|^2}{\|G\|_F\|y_cy_c^\top\|_F}；
  \]
- 分阶段成本与存储量。

成本拆分：

- 训练/landmark 核构建时间；
- 256 验证样本及空集核时间；
- 9 个完整上下文及空集核时间；
- 各核块 `nbytes`；
- 进程累计峰值内存，明确标为累计值，不作为单核峰值。

## 6. 输出与原子性

`--run` 完成后写入：

```text
reports/experiment2/qk0/<full_run_id>/
  config.yaml
  index.npz
  predictions.npz
  models.npz
  summary.json
  run_meta.json
```

- `models.npz`：五个选中模型的 `inv_sqrt`、`w`、`lambda` 和 RBF `gamma`；
- `summary.json`：每个核的 λ 行、选中 λ、验证指标、诊断、成本、`gate_assessment`；
- `run_meta.json`：配置/缓存/索引/代码身份、命令、环境和模式；
- 全部文件先写入 staging 目录，核验完整后 `os.replace` 为正式目录；
- 中断不会留下可被误认为完整的正式目录。

## 7. 协议门槛评估

`gate_assessment` 按配置预设规则生成，不在看到结果后改判断：

- 核非对角标准差 ≥ 0.001；
- 有效秩 ≥ 5；
- 量子核验证遗憾不超过最佳经典核：
  - 最佳经典遗憾 ≥ 0.005 时用 10% 相对门槛；
  - 低于 0.005 时用 0.005 绝对容差；
- 单核累计时间不超过 3600 s。

## 8. 集成测试

新增 `tests/experiment2/test_qk_i2.py`：

- λ 选择：regret → 验证 MAE → λ 顺序；
- 有效秩降序累计；
- 中心化 KTA 与直接 `Kc=Phi_c Phi_c^T` 公式一致；
- 五种核的极小端到端链：
  - 核块构建 → KRR → 验证样本 → 完整上下文 → 空集锚定 → 遗憾；
- dry-run 使用真实 `full_<hash>/` 输出路径且不创建目录；
- 索引计数和 351,360 调用数。

## 9. 实际资源

| 核 | 实际时间 |
| --- | ---: |
| QK-A | 510.47 s |
| QK-B | 961.36 s |
| 量子核合计 | 约 24.5 min |
| 经典核 | 可忽略 |

每个量子核矩阵约 2.81 MB；进程累计峰值内存约 748 MB。

## 10. 执行结果

完整 QK-0 已执行：

- 512/256/128 核矩阵完成；
- 完整 QK-0 选参完成；
- 9 个验证上下文指标完成；
- gate 未通过；
- QK-1 未启动。

结果见 `14-QK-0结果审核.md`。
