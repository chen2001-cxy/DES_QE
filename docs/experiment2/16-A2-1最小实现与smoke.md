# A2-1R 最小实现与 smoke（复测）

> 状态：A2-1R 复测完成；只验证实现与资源，不产生效果结论。  
> 未运行正式三种子、选模、评价、L1/L2。

## 1. A2-1R 修正项

相对上一轮 A2-1：

1. 修复 `MLPHead.forward` 的跨样本广播：
   - `x: (B,S,6)`，`empty: (B,1,6)`；
   - 输出严格为 `(B,S)`；
   - 训练循环增加 `pred.shape == target.shape` 断言。
2. 图距离改为**无权跳数**：
   - `A_pool` 保留原高斯相似度；
   - `D_pool` 使用 `adj > 0` 的无权最短路；
   - 不可达节点对使用有限哨兵 `1.0`，不转成 0。
3. 标准化器保持前导维度：
   - `(4,6) → (4,6)`；
   - `(B,S,6) → (B,S,6)`。
4. 机器字段改名：
   - `encoder_grad_norm_min_max`；
   - `first_batch_loss` / `last_batch_loss`；
   - `first_epoch_mean_loss` / `last_epoch_mean_loss`；
   - `head_grad_norm_min_max`。
5. 增加头部形状、空集锚定、图距离语义测试。

## 2. 文件

| 文件 | 内容 |
| --- | --- |
| `configs/experiment2/a2_smoke.yaml` | seed 0 / 3 epoch smoke 配置 |
| `src/qe/quantum/a2_structure.py` | 结构数据、编码器、三个头部、标准化 |
| `scripts/experiment2/17_a2_smoke.py` | A2-1R smoke 入口 |
| `tests/experiment2/test_a2_structure.py` | 结构编码器、头部、距离、标准化测试 |
| `reports/experiment2/a2/smoke_seed0/smoke.json` | 机器结果 |

## 3. 参数量

| 模块 | 参数量 |
| --- | ---: |
| 结构编码器 | **17,862** |
| E-MLP | 4,673 |
| E-PQC-0 | 18 |
| E-PQC-C | 18 |

## 4. 表示与标准化

- 训练表示：`216 × 141 × 6`；
- 验证表示：`108 × 141 × 6`；
- 表示 SHA-256：
  `f88ed5147a7f9a208fa21353f61aa8e38ba64e7851e7559d77e0fa4fb277462d`；
- 三个头部的 `repr_hash` 完全一致；
- 标准化器只用训练段非空已见集合：30,240 个；
- 未读取评价段。

## 5. Smoke 结果

设置：

```text
seed 0
train contexts 216
validation contexts 108
train sets/context 141
encoder 3 epochs
three heads each 3 epochs
torch threads 1
```

### 时间

| 阶段 | 时间 |
| --- | ---: |
| 编码器 3 epoch | 17.37 s |
| E-MLP 3 epoch | 0.301 s |
| E-PQC-0 3 epoch | 6.757 s |
| E-PQC-C 3 epoch | 7.781 s |

### 损失与梯度

| 头部 | 首 batch loss | 末 batch loss | 首 epoch 均值 | 末 epoch 均值 | 梯度范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E-MLP | 1.6237 | 0.6394 | 0.6149 | 0.5067 | 0.0424 – 6.2649 |
| E-PQC-0 | 32.3940 | 19.6670 | 28.2524 | 20.3511 | 18.5406 – 28.8372 |
| E-PQC-C | 12.3266 | 5.8451 | 11.8726 | 7.0900 | 8.3186 – 15.8483 |

编码器梯度范围：`0.2527 – 3.0484`。

### 冻结检查

三个头部反传后，编码器 15 个参数张量的 `grad` 全部为 `None`；冻结有效。

峰值内存：约 **1.15 GB**。

## 6. 头部输出形状与空集

测试覆盖：

- B=4, S=7 时三个头部输出均为 `(4,7)`；
- B=512, S=1 时输出 `(512,1)`；
- 空集输入减自身严格为 0；
- 不再依赖广播碰巧通过损失计算。

## 7. 图距离语义

- 边权只保留在 `A_pool`；
- `D_pool` 使用无权跳数；
- 0.1 和 0.9 的边都只算 1 跳；
- 不可达节点对使用有限哨兵 `1.0`；
- 测试覆盖“弱边不等于短边”“不可达不等于 0”。

三个候选池不包含孤立节点索引 26；实现仍处理不可达情况。

## 8. 测试

新增/更新 `tests/experiment2/test_a2_structure.py`：

- 节点同步重排不变；
- \(r_{ij}=r_{ji}\)；
- 空集严格为零；
- \(k=1\) 关系池化严格为零；
- 编码器冻结后头部反传无编码器梯度；
- 三个头部输出形状；
- 空集锚定；
- 图跳数距离语义；
- 标准化器 2D/3D 形状。

## 9. 正式成本粗估

按复测时间：

```text
3 seeds × (编码器约 17.4 s + E-MLP 约 0.3 s
           + 两个 PQC 头约 14.5 s)
≈ 1.6 min 计算时间
```

这是 smoke 外推，不含数据加载、保存和 CPU 波动；正式训练仍需完整 smoke 复核。

## 10. 当前边界

本次只验证：

- 结构输入能进入模型；
- 三个头部形状和锚定正确；
- 图距离语义正确；
- 标准化维度正确；
- 编码器与头部训练链可运行；
- 冻结表示有效。

未运行：

- 三个正式种子；
- 正式选模；
- 评价段；
- L1/L2；
- no-graph / no-node-id 消融；
- 全网络闭环。
