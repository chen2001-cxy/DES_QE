# PennyLane 五天入门路线（面向实验二）

> 目标不是学完 PennyLane，而是五天具备“写 4–6 比特 PQC、训练、做纠缠/重上传消融、接集合效用回归”的能力。
> 适用环境：`des_qe_pl`（Python 3.14.7，PennyLane 0.45.1，CPU）。
> 实验一已冻结；本路线只服务实验二探索，不改动 `experiments/exp1_*`、`reports/` 与 `data_processed/`。

## 0. 每天开始前

```powershell
conda activate des_qe_pl
python -c "import pennylane as qml; print(qml.__version__)"
```

预期输出：`0.45.1`。

建议每天新建一个临时脚本，放在 `tmp/pl_dayN.py`，不要直接改正式代码。

---

## 第 1 天：线路与测量

### 学什么

**点开 `Quantum circuits` 和 `Measurements`**

- `qml.device`
- `@qml.qnode`
- `qml.RX` / `RY` / `RZ`
- `qml.CNOT`
- `qml.expval(qml.PauliZ(i))`
- `qml.draw`

### 必做代码

```python
import pennylane as qml
from pennylane import numpy as np

dev = qml.device("default.qubit", wires=2)

@qml.qnode(dev)
def circuit(x):
    qml.RX(x, wires=0)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(1))

print("value =", circuit(0.3))
print("grad  =", qml.grad(circuit)(np.array(0.3)))
print(qml.draw(circuit)(0.3))
```

预期：

```text
value ≈ 0.9553364891
grad  ≈ -0.2955202067
```

### 当天验收

- [x] 能解释 `RX(0.3)` 后 $|0\rangle$ 的概率幅；
- [ ] 能解释 `CNOT` 后为什么测量第二个比特得到 `cos(0.3)`；
- [x] 能画出线路图并指出每个门的作用。

### 不要做

不要打开 Quantum Chemistry、Compiling、Catalyst、插件后端章节。

---

## 第 2 天：梯度与训练

### 学什么

**点开 `Gradients and training`。看官方是怎么写优化器循环（`opt.step_and_cost`）的。**

- `qml.grad` 与 `qml.jacobian`
- `qml.AdamOptimizer`
- `step_and_cost`
- `diff_method="parameter-shift"` 与 `backprop` 的区别

### 必做代码

```python
import pennylane as qml
from pennylane import numpy as np

dev = qml.device("default.qubit", wires=2)

@qml.qnode(dev)
def circuit(w):
    qml.RY(w[0], wires=0)
    qml.CNOT(wires=[0, 1])
    qml.RY(w[1], wires=1)
    return qml.expval(qml.PauliZ(1))

def cost(w):
    return (circuit(w) - 0.5) ** 2

w = np.array([0.1, 0.2], requires_grad=True)
opt = qml.AdamOptimizer(0.1)

for step in range(80):
    w, c = opt.step_and_cost(cost, w)
    if step % 20 == 0:
        print(step, float(c), w)

print("final", circuit(w))
```

### 当天验收

- [x] 损失单调下降；

- [ ] 能说出为什么有限 shots 下要用 parameter-shift；

  **假设你要在一个满是狂风的黑夜里（有限 shots 的噪声）测量一座山的坡度（梯度）。**

  - **有限差分法**：相当于你向前走 1 毫米，向后走 1 毫米，然后对比高度差。因为风太大（误差大），这 2 毫米的高度差根本测不准，完全被噪声淹没。
  - **Parameter-Shift**：相当于你大步流星地向前走 90 步，向后走 90 步。虽然风依然很大，但 180 步带来的高度差（信号）极其明显，你除以 2（甚至不用除以极小数），就能准确算出当前的坡度。

- [ ] 能手算一个单参数 `RX` 的梯度并与 `qml.grad` 对照。

---

## 第 3 天：模板与纠缠结构

### 学什么

**点开 `Templates`。看 `StronglyEntanglingLayers` 的参数形状怎么填。**

- `qml.StronglyEntanglingLayers`
- 权重形状 `(layers, wires, 3)`
- 无纠缠 / 线性 / 环 / 全连接四种拓扑

### 必做代码

```python
import pennylane as qml
from pennylane import numpy as np

n = 4
dev = qml.device("default.qubit", wires=n)

@qml.qnode(dev)
def circuit(x, weights):
    for i in range(n):
        qml.RY(x[i], wires=i)
    qml.StronglyEntanglingLayers(weights, wires=range(n))
    return qml.expval(qml.PauliZ(0))

x = np.array([0.1, 0.2, 0.3, 0.4])
weights = np.random.random((2, n, 3), requires_grad=True)

print(circuit(x, weights))
print(qml.draw(circuit)(x, weights))
```

### 当天验收

- [ ] 能改 `layers` 从 1 到 3，观察线路深度；
- [ ] 能统计双比特门数量；
- [ ] 能画出四种纠缠拓扑的差别。

### 注意

`StronglyEntanglingLayers` 的门序由模板固定；如果你的消融要求“只改拓扑、不改参数量”，需要自己写一个最小的 `CNOT` 层，不要直接比较不同模板。

---

## 第 4 天：数据重上传

### 目标结构

**用 Day 1 的编码门（RY）和 Day 3 的模板（Template）自己像搭积木一样拼起来。**

```text
RY(x) → 变分层 → CNOT → RY(x) 再次编码 → 变分层 → 测量
```

### 必做代码

```python
import pennylane as qml
from pennylane import numpy as np

n = 4
dev = qml.device("default.qubit", wires=n)

@qml.qnode(dev)
def circuit(x, w):
    for i in range(n):
        qml.RY(x[i], wires=i)

    for layer in range(2):
        for i in range(n):
            qml.RX(w[layer, i, 0], wires=i)
            qml.RY(w[layer, i, 1], wires=i)
        for i in range(n):
            qml.CNOT(wires=[i, (i + 1) % n])
        for i in range(n):
            qml.RY(x[i], wires=i)   # 数据重上传

    return qml.expval(qml.PauliZ(0))
```

### 当天验收

做一个 2×2 消融表：

| 结构 | 重上传 0 次 | 重上传 2 次 |
| --- | --- | --- |
| 无纠缠 | 跑一次 | 跑一次 |
| 环纠缠 | 跑一次 | 跑一次 |

每个格子训练 50 步，记录最终损失。

### 注意

重上传不是越多越好；层数增加会同时增加参数、深度和过拟合风险。实验二只比较 0/1/2 次，不要一上来堆 6 层。

---

## 第 5 天：接一个合成高阶任务

### 任务

**接实验一的真实数据，做消融。**

用 4 比特 PQC 学习三节点 parity：

```text
y = x1 XOR x2 XOR x3
```

### 数据

随机生成 200 组 `x ∈ {0,1}^3`，标签为 parity；输入编码为 0/π 或 0/π/2。

### 必做对照

| 模型 | 参数量 | 目的 |
| --- | --- | --- |
| 无纠缠 PQC | 记录 | 下界 |
| 环纠缠 PQC | 记录 | 局部高阶 |
| 全连接 PQC | 记录 | 上界参考 |
| 同参数量 MLP | 记录 | 经典对照 |

### 验收

- [ ] 三种子均值与标准差；
- [ ] 训练/测试 MSE；
- [ ] 至少一张损失曲线；
- [ ] 能回答“PQC 是否学到了 parity，而不是记住了样本”。

如果 parity 都学不稳，不要进入真实传感器数据。

---

## 实验二接入顺序

五天结束后，按这个顺序接真实任务：

1. 从实验一 `07/07b` 找 **|I3| 最大且跨种子稳定**的三节点组；
2. 如果没有稳定组，先用合成 parity/AND 任务验证线路；
3. 从 `09` 集合缓存取 3–6 节点子集的特征与真实效用标签；
4. 用 PQC 预测效用，和加性、Deep Sets、同参数量 MLP 对比；
5. 只报告**预测 MAE / 选择遗憾 / 资源开销**，不报告“量子加速”。

### 标签来源

- 优先复用实验一缓存：`reports/09_set_cache_*.npz`；
- 若需要重新计算子集效用，必须使用冻结重建器与实验一相同评价口径；
- 不得修改 `reports/` 与 `data_processed/` 中的实验一产物。

---

## 实验纪律

1. **三种子起步**，报告均值、标准差、逐种子结果。
2. **预测误差与选择遗憾分开**，不要混读。
3. **Shots 单独报告**：解析、100、1000、10000 不能混在一起。
4. **容量匹配**：PQC、经典编码器、MLP 的参数量与训练样本数要接近。
5. **量子分支消融**：冻结或置零量子输出，检查经典编码器是否已经包办一切。
6. **不宣称量子加速**：模拟器墙钟时间不是量子硬件时间。
7. **不改实验一**：所有新代码放实验二目录或 `tmp/`。

---

## 推荐阅读顺序

1. 官方文档左侧：**Quantum circuits**
2. **Gradients and training**
3. **Quantum operators**
4. **Measurements**
5. **Templates**
6. **Inspecting circuits**

读完这六项就停。不要按目录从头读到尾。

论文优先读：

- [6] 数据重上传的预测性能与深度关系；
- [4] 可训练性与去量子化；
- [5] 量子强化学习基准（学统计比较）；
- [7] 量子核集中（只读结论，暂不做量子核）。

---

## 五天总验收清单

- [ ] 能独立写出带梯度的 2–4 比特线路；
- [ ] 能解释角度编码、纠缠、测量各自作用；
- [ ] 能跑 `StronglyEntanglingLayers` 并统计资源；
- [ ] 能实现数据重上传并做 2×2 消融；
- [ ] 能在 parity 任务上完成三种子对照；
- [ ] 能说清楚“量子模块可能无效”的判定标准。

完成后再开始实验二的正式代码，不要提前把 PQC 接进节点选择主链。
