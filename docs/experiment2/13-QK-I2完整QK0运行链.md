# QK-I2 完整 QK-0 运行链（实现，未执行）

> 状态：运行链实现与 dry-run 通过；完整 512/256/128 计算尚未执行，等待审核。

## 1. 本轮范围

实现完整 QK-0 运行链，默认 dry-run：

```text
scripts/experiment2/16_run_qk0_full.py
```

命令：

```powershell
python scripts/experiment2/16_run_qk0_full.py --dry-run
python scripts/experiment2/16_run_qk0_full.py --run
```

- 不带 `--run`：只校验索引、核、λ 网格、调用数和输出路径，不计算核矩阵；
- `--run`：执行完整 QK-0；
- 输出目录已存在时拒绝运行，不覆盖；
- `--rebuild-index` 是唯一允许写索引的入口，dry-run 不写文件。

## 2. 固定数据与索引

| 项 | 值 |
| --- | ---: |
| 训练样本 | 512 |
| 验证样本 | 256 |
| landmarks | 128 |
| 验证上下文 | 9 |
| 评价上下文 | 0 |
| 抽样阶数 | k=1/2/3 |
| 每量子核调用数 | 351,360 |

五种核共用同一索引、同一训练/验证样本、同一 landmarks 和同一 RBF `gamma`。

## 3. 选参

- λ 网格：`0.001, 0.01, 0.1, 1.0, 10.0`；
- 对每个核，核矩阵只计算一次；
- 每个 λ 复用同一组 `K_nm / K_mm / K_val / K_val0 / K_ctx / K_ctx0`；
- 只在验证段选择：
  1. 9 个完整验证上下文的 k=1/2/3 平均选择遗憾；
  2. 并列时比较 256 个验证样本的预测 MAE；
  3. 再按 λ 预设顺序决定。
- 评价段不参与任何选择。

## 4. 核诊断

每个核输出：

- `K_mm` 非对角均值/标准差；
- 对角线均值；
- 最小特征值；
- 加 jitter 后的条件数；
- 中心化核矩阵的有效秩（95% 方差）；
- 中心化 kernel-target alignment；
- 核构建时间；
- QNode 调用数；
- 峰值内存。

## 5. 输出

`--run` 完成后写入：

```text
reports/experiment2/qk0/<full_run_id>/
  config.yaml
  index.npz
  predictions.npz
  summary.json
  run_meta.json
```

`run_meta.json` 记录：

- 配置、索引、缓存 SHA-256；
- 脚本、`kernel.py`、`qk0.py`、`experiment.py` SHA-256；
- 运行命令、Python 版本、主机名；
- 运行模式。

`summary.json` 记录每个核的 λ 行、选中的 λ、验证指标、核诊断和成本。

`predictions.npz` 只包含 9 个验证上下文的预测和标签，不含评价段。

## 6. 资源预算

基于 QK-I1 smoke 的线性外推：

| 核 | 预计时间 |
| --- | ---: |
| QK-A | 约 512 s |
| QK-B | 约 965 s |
| 经典核 | 可忽略 |
| 合计 | 约 25 min |

实际以运行结果为准；完整计算尚未执行。

## 7. 测试

新增 `tests/experiment2/test_qk_i2.py`：

- λ 选择的 regret → MAE → λ 顺序；
- 核诊断的维度和有限性；
- dry-run 计划使用 512/256/128/9 和 351,360 调用数。

## 8. 边界

QK-I2 当前只完成运行链接线。

未执行：

- 完整 512/256/128 核矩阵；
- 完整 QK-0 选参；
- 完整 QK-0 验证指标；
- QK-1 评价。

通过审核并确认预算后，才运行完整 QK-0。
