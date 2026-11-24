# PQC V1 最小实现说明

> 状态：最小接口与单步 smoke 已实现；未进行正式训练、未生成结果、未跑正式数据。

## 1. 新增文件

| 文件 | 作用 |
| --- | --- |
| `src/qe/quantum/features.py` | METR-LA 缓存读取、6 维组合摘要、划分、标准化、空集摘要、未见组合索引 |
| `src/qe/quantum/pqc.py` | 6 qubit、2 轮重上传、环状 CNOT、6 个 Z 期望、无 bias 线性读出、空集锚定 |
| `src/qe/quantum/classical.py` | 同输入 MLP 对照（相同 6 维摘要、空集锚定） |
| `scripts/experiment2/01_pqc_smoke.py` | 4 个上下文、1 步优化器的接线检查 |
| `tests/experiment2/test_quantum_features.py` | 特征形状、空集摘要、划分、未见组合索引 |
| `tests/experiment2/test_pqc_model.py` | PQC 前向、空集锚定、梯度、一次更新；同输入 MLP 空集锚定 |

## 2. 接口

特征：

```text
[last_value_mean, age_mean, variability_mean, degree_mean, k/3, time_sin]
```

- 只用训练段且只用已见组合拟合标准化参数；
- 角度映射：`pi/2 * tanh(standardized)`；
- 空集原始摘要：前五项为 0，`time_sin` 保留当前上下文；
- 空集锚定使用“标准化后的空集摘要”单独传入，不在模型内把标准化输入直接清零。

模型：

- `PQCConfig(n_qubits=6, n_layers=2, ring=True)`；
- `default.qubit` statevector；
- QNode 使用 `AngleEmbedding` 批量前向，一次处理整批样本；
- 数据编码位于每轮循环内，2 轮重上传是真正的重复编码，不是只编码一次；
- 训练层交替 RX/RY，避免无 CNOT 时两层同轴 `RY` 退化为单层；
- 6 个 Z 期望 → 无 bias 无 bias 线性读出；bias 在空集差分中会抵消，已移除；
- `forward(x, empty)` 返回 `g(q_S)-g(q_empty)`；
- 空集行使用 `torch.unique` 去重后只算一次，再映射回批内；
- `SameInputMLP.forward(x, empty)` 使用同一套输入与锚定；
- 未见组合的标准化与标签尺度只用“训练段 + 已见组合”拟合，留出组合不参与预处理。

## 3. 测试

```powershell
python -m pytest tests/experiment2 -q -p no:cacheprovider
# 7 passed
```

smoke：

```powershell
python scripts/experiment2/01_pqc_smoke.py --contexts 4
# pqc: subset=1 n=4 forward/backward/update completed
# mlp: subset=1 n=4 forward/backward/update completed
# smoke only; losses vary with initialization and are not reported as results
```

smoke 只验证接线、前向、反向与一次更新；loss 数值不构成模型比较。

## 4. 未做

- 未做正式训练、早停、调参或多模型比较；
- 未生成 `data_processed/experiment2/`、`runs/`、`reports/`；
- 未做未见组合评价；
- 未接入全网络重建；
- 未做量子核或 QAOA。

## 5. 下一步

在协议参数审核后实现：

1. 训练/验证/评价循环；
2. 同输入 MLP、加性、二阶岭回归、Deep Sets 的统一比较；
3. 留出组合索引与已见/未见组合报告；
4. 含/不含环状 CNOT 的配对比较；
5. 成本记录与结果表。
