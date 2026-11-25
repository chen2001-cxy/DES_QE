# A2-1 最小实现与 smoke

> 状态：seed 0、编码器 3 epoch、三个头部各 3 epoch 的 smoke 完成；未运行正式三种子、选模、评价或 L1/L2。

## 1. 实现范围

新增：

| 文件 | 内容 |
| --- | --- |
| `configs/experiment2/a2_smoke.yaml` | smoke 配置 |
| `src/qe/quantum/a2_structure.py` | 结构数据、编码器、经典/量子头、标准化 |
| `scripts/experiment2/17_a2_smoke.py` | seed 0 三 epoch smoke |
| `tests/experiment2/test_a2_structure.py` | 置换、对称、空集、k=1、冻结、表示一致性测试 |

## 2. 输入接口

- 节点特征：每上下文 `(10, 16)`；
- 集合掩码：每上下文 141 个训练已见集合；
- 全局节点身份：`pool_nodes → node_ids` 映射；
- 池内邻接与图距离：`adj_sym_noloop.npy`；
- 上下文：day/slot/time_sin/time_cos/pool；
- 不读取评价段。

## 3. 编码器

- 节点编码：16 维特征 + 16 维全局节点嵌入 + 掩码；
- 对称节点对编码：`[h_i+h_j, |h_i-h_j|, A_ij, D_ij]`；
- 节点池化：mean + max；
- 关系池化：mean + max；
- 空集：显式零向量；
- `k=1`：关系池化为零；
- 输出：6 维。

参数量：**17,862**。

## 4. 三个头部

| 头部 | 参数量 |
| --- | ---: |
| E-MLP | 4,673 |
| E-PQC-0 | 18 |
| E-PQC-C | 18 |

三个头部使用同一冻结编码器的同一六维表示。

## 5. Smoke 结果

运行设置：

```text
seed 0
train contexts 216
validation contexts 108
train sets/context 141
standardizer nonempty train sets 30,240
encoder 3 epochs
three heads each 3 epochs
torch threads 1
```

六维表示：

- 形状：`216 × 141 × 6`；
- 验证表示：`108 × 141 × 6`；
- 表示 SHA-256：`78647f4115191f1e842b088d55e1171fce5e7d9f4640227de94a071deed86248`；
- 三个头部的 `repr_hash` 完全一致。

| 阶段 | 时间 |
| --- | ---: |
| 编码器 3 epoch | 20.06 s |
| E-MLP 3 epoch | 368.73 s |
| E-PQC-0 3 epoch | 6.79 s |
| E-PQC-C 3 epoch | 7.79 s |

编码器梯度：

- 首个 epoch 记录的最小/最大梯度范数：`0.2529 / 3.0423`；
- 梯度非零，训练链正常。

头部 loss：

| 头部 | 首 epoch loss | 末 epoch loss | 最后梯度范数 |
| --- | ---: | ---: | ---: |
| E-MLP | 1.6098 | 1.1821 | 0.2737 |
| E-PQC-0 | 32.6185 | 19.8421 | 21.1127 |
| E-PQC-C | 12.4714 | 5.9481 | 8.5741 |

编码器冻结检查：

- 三个头部反传后，编码器 15 个参数张量的 `grad` 全部为 `None`；
- 未出现编码器梯度；
- 三个头部使用同一表示哈希。

峰值内存：约 **6.12 GB**。

## 6. 测试

`tests/experiment2/test_a2_structure.py` 覆盖：

- 节点同步重排后编码器输出不变；
- 对称节点对编码交换 \(i,j\) 输出不变；
- 空集编码严格为零；
- \(k=1\) 关系池化严格为零；
- 编码器冻结后头部反传不产生编码器梯度；
- 同一表示重复哈希一致；
- 标准化器只在给定训练表示上拟合。

## 7. 正式成本粗估

按 smoke 观测：

```text
3 seeds × (编码器约 20 s + E-MLP 约 369 s + 两个 PQC 头约 15 s)
≈ 20.2 min 计算时间
```

这是 smoke 时间外推，不含数据加载、保存和可能的 CPU 波动；E-MLP 的 369 s 明显高于两个 PQC 头，正式预算以完整实现后的 smoke 复核为准。

## 8. 当前边界

本次 smoke 只验证：

- 结构输入能进入模型；
- 编码器和三个头部能前向/反向；
- 冻结编码器有效；
- 同一 seed 三个头部使用同一表示；
- 空集和 k=1 行为符合协议。

没有运行：

- 三个正式种子；
- 正式选模；
- 评价段；
- L1 或 L2；
- no-graph/no-node-id 消融；
- 全网络闭环。
