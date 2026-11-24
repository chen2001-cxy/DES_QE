# PennyLane 依赖确认（DES_QE）

> 状态：已获批准并在 `des_qe_ds` 安装；本文件保留安装前依赖差异与版本边界。  
> 安装与兼容性结果见 [PennyLane 兼容性检查](04-PennyLane兼容性检查.md)。

## 1. 当前环境

| 项 | `des_qe_ds`（正式统一环境） |
| --- | --- |
| Python | 3.14.7 |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| networkx | 3.6.1 |
| packaging | 26.3 |
| PennyLane | **0.45.1（已安装）** |
| PennyLane-Lightning | **0.45.0（已安装）** |
| PyTorch | 2.15.0+cu132 |

`pip check`：无损坏依赖。

## 2. 依赖文件

新增独立文件：

```text
requirements-quantum.txt

-r requirements-ds.txt

pennylane==0.45.1
pennylane-lightning==0.45.0
```

层次：

- `requirements.txt`：经典主链；
- `requirements-ds.txt`：经典主链 + PyTorch；
- `requirements-quantum.txt`：上述全部 + PennyLane/Lightning。

实际环境快照：`docs/assets/env/des_qe_ds_quantum_pip_freeze.txt`。

## 3. 安装前缺少的包（记录）

### 直接依赖

| 包 | 安装版本 |
| --- | --- |
| `pennylane` | 0.45.1 |
| `pennylane-lightning` | 0.45.0 |

`pennylane-lightning` 是 PennyLane 元数据依赖；V1 使用 `default.qubit`，不直接调用 Lightning，但标准安装会带入。

### 传递依赖

`autoray==0.8.4`、`autograd==1.8.0`、`appdirs==1.4.4`、`cachetools==8.0.2`、`diastatic-malt==2.15.3`、`gast==0.7.0`、`requests==2.34.2`、`rustworkx==0.18.1`、`scipy-openblas32==0.3.34.481.3`、`tomlkit==0.15.2`、`typing_extensions==4.16.0`。

### 已满足

`numpy==2.5.4`、`scipy==1.18.1`、`networkx==3.6.1`、`packaging==26.3`。

## 4. 安装命令

```powershell
D:\anaconda3\envs\des_qe_ds\python.exe -m pip install pennylane==0.45.1 pennylane-lightning==0.45.0
```

已执行；结果：

- `pip check` 通过；
- `default.qubit` 6 qubit 前向、Torch 梯度、一次 Adam 更新通过；
- `lightning.qubit` 可创建设备，但不支持本测试线路的 Torch `backprop`；V1 不依赖 Lightning 梯度。

## 5. 边界

- 不在 `des_qe_pl` 继续正式实验；该环境仅作练习参照；
- V1 只需要 `default.qubit` 的 statevector 解析期望；`lightning.qubit` 不是本轮必需，但作为标准依赖安装；
- 依赖已批准；项目总入口的环境/依赖结构由 Codex 维护。
