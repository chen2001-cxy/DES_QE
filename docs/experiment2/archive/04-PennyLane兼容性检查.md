# PennyLane 兼容性检查（des_qe_ds）

> 状态：安装后最小兼容性检查完成。  
> 范围：只验证 6 qubit statevector 线路、Torch 梯度、一次参数更新和现有测试；不训练集合效用模型，不跑正式数据。

## 1. 安装结果

```powershell
D:\anaconda3\envs\des_qe_ds\python.exe -m pip install pennylane==0.45.1 pennylane-lightning==0.45.0
```

安装成功：

| 包 | 版本 |
| --- | --- |
| `pennylane` | 0.45.1 |
| `pennylane-lightning` | 0.45.0 |
| `torch` | 2.15.0+cu132 |
| `numpy` | 2.5.4 |
| `scipy` | 1.18.1 |

`pip check`：`No broken requirements found.`

## 2. 导入与设备

- `import pennylane`：通过；
- `import pennylane_lightning`：通过；
- `default.qubit`：可用；
- `lightning.qubit`：设备可创建；
- `lightning.qubit` 不支持本测试线路的 Torch `backprop`；V1 使用 `default.qubit`，不依赖 Lightning 梯度。

## 3. 最小线路检查

线路：

- 6 qubit；
- 2 轮 `RY` 数据重上传；
- 每轮 6 个可训练 `RY`；
- 环状 CNOT：`0→1→2→3→4→5→0`；
- 6 个 `PauliZ` 期望。

结果：

- 前向输出 shape：`(6,)`，全部有限；
- Torch `backprop` 梯度：有限，梯度范数约 `3.40`；
- Adam 一步更新后参数变化，且保持有限；
- `default.qubit` statevector 路径可正常完成前向、反向和更新。

该检查验证的是线路可运行性，不是模型效果，也不代表集合效用任务上的收益。

## 4. 测试

新增 `tests/test_pennylane_compat.py`：

- 6 qubit 前向 + Torch 梯度 + 一次参数更新；
- Lightning 设备可创建。

执行：

```powershell
python -m pytest tests/test_pennylane_compat.py -q -p no:cacheprovider
# 2 passed

python -m pytest -q -p no:cacheprovider
# 128 passed, 2 skipped
```

新增测试没有破坏实验一环境；原有测试仍通过。

## 5. 依赖文件

新增：

```text
requirements-quantum.txt
```

内容：

```text
-r requirements-ds.txt

pennylane==0.45.1
pennylane-lightning==0.45.0
```

实际安装环境快照：

```text
docs/assets/env/des_qe_ds_quantum_pip_freeze.txt
```

安装后实际解析到的关键传递版本：`autograd==1.8.0`、`autoray==0.8.4`、`appdirs==1.4.4`、`cachetools==8.0.2`、`diastatic-malt==2.15.3`、`gast==0.7.0`、`requests==2.34.2`、`rustworkx==0.18.1`、`scipy-openblas32==0.3.34.481.3`、`tomlkit==0.15.2`、`typing_extensions==4.16.0`。

## 6. 边界

- 未训练 PQC；
- 未读取集合效用缓存训练模型；
- 未跑正式数据；
- 未修改实验一结果或缓存；
- 未修改 `AGENTS.md`、`README.md`、`docs/STRUCTURE.md`（由 Codex 维护）。

下一检查点：按协议实现 PQC V1 输入接口、空集锚定、6 维摘要与经典对照；实现前仍需协议审核确认具体训练参数。
