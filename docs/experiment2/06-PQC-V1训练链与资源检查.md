# PQC V1 训练链与资源检查

> 状态：训练链已实现；只运行了 M1 的 3 epoch 资源检查，未运行完整网格、未运行评价段效果比较。

## 1. 新增文件

| 文件 | 作用 |
| --- | --- |
| `configs/experiment2/pqc_v1.yaml` | V1 候选配置：留出、模型、训练、调参、阈值、输出路径 |
| `data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz` | 固定未见组合索引 |
| `scripts/experiment2/02_train_pqc_v1.py` | 组合索引、单模型训练、checkpoint、资源检查 |
| `scripts/experiment2/03_evaluate_pqc_v1.py` | 读取冻结 checkpoint，输出评价指标 |
| `src/qe/quantum/experiment.py` | 数据接口、同阶候选域、遗憾、索引与 run_id |
| `src/qe/quantum/train.py` | 模型构造、训练、岭回归、评价辅助 |

## 2. 固定组合索引

```text
data_processed/experiment2/metr_la/combinations/combination_index_seed2026.npz
SHA-256 C9A70603123D6AE9E4335C19C680C25020148A18B0A018BFB96E2D0DDD6CC975
```

- 未见组合：35 个（2/9/24，按 k=1/2/3 分层）；
- 已见组合：141 个（含空集）；
- 同阶候选域：
  - k=1：10；
  - k=2：45；
  - k=3：120；
- 空集不进入固定 k 选择域；
- 训练/验证只使用已见组合。

## 3. 资源检查

只运行：

- 模型 M1；
- 学习率 `1e-3`；
- 初始化尺度 `0.01`；
- seed 0；
- 3 个 epoch；
- batch 8 contexts。

结果：

| 项 | 实测 |
| --- | ---: |
| 第 1 epoch | 4.5697 s |
| 第 2 epoch | 2.2411 s |
| 第 3 epoch | 2.3292 s |
| 总计时 | 10.8254 s |
| 峰值内存 | 约 1040 MB |
| 单配置全量外推 | 约 58,457 s（约 16.24 h） |

外推假设：

- 6 个模型族 × 6 组配置 × 3 个种子 = 108 次运行；
- 每次最多 150 epoch；
- 使用本次 M1 的单 epoch 平均时间线性外推；
- 未计入评价、数据加载波动和调参选模开销。

这是资源量级估计，不是实际总耗时。

## 4. 训练链检查

新增测试覆盖：

- 未见组合不进入训练/验证；
- 标准化只用训练段已见组合；
- k=1/2/3 的候选域为 10/45/120；
- 预测并列时固定索引优先；
- checkpoint 保存/恢复后前向一致；
- run_id 含模型编号与种子。

执行：

```text
tests/experiment2: 12 passed
```

## 5. 未做

- 未运行完整网格；
- 未运行评价段，避免在预算确认前产生效果结果；
- 未运行六类模型的正式比较；
- 未生成 `reports/experiment2/` 效果结果；
- 未修改实验一缓存或结果。

下一步：用户确认总时间预算后，再决定是否运行完整网格；否则先缩小网格或只运行单模型主轮。
