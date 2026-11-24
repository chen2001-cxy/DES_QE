# PennyLane 依赖确认（DES_QE）

> 状态：只读核对，不安装、不修改 requirements。  
> 目的：确认在统一环境 `des_qe_ds` 中运行 PennyLane 需要新增哪些包。  
> 结论：`des_qe_ds` 当前没有 PennyLane；PennyLane 0.45.1 在同样的 Python 3.14.7 下已在 `des_qe_pl` 中实际导入成功，兼容性无版本冲突迹象。

## 1. 当前环境

| 项 | `des_qe_ds`（正式统一环境） |
| --- | --- |
| Python | 3.14.7 |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| networkx | 3.6.1 |
| packaging | 26.3 |
| PennyLane | **未安装** |
| PennyLane-Lightning | **未安装** |

`python -m pip check`：无损坏依赖。

## 2. 参照环境

`des_qe_pl` 与 `des_qe_ds` 使用相同 Python 3.14.7；其中 PennyLane 0.45.1 已成功导入：

```text
pennylane 0.45.1
default.qubit (pennylane-0.45.1)
lightning.qubit (pennylane_lightning-0.45.0)
```

## 3. 需要新增的包

### 直接依赖

| 包 | 参照版本 | 当前 ds | 说明 |
| --- | --- | --- | --- |
| `pennylane` | 0.45.1 | 缺 | 主包 |
| `pennylane-lightning` | 0.45.0 | 缺 | PennyLane 元数据依赖；V1 用 `default.qubit` 不直接调用它，但标准安装会带入 |

### 传递依赖（当前 ds 缺）

| 包 | 参照版本 |
| --- | --- |
| `autoray` | 0.8.4 |
| `autograd` | 1.8.0 |
| `appdirs` | 1.4.4 |
| `cachetools` | 8.0.0 |
| `diastatic-malt` | 2.15.3 |
| `gast` | 0.7.0 |
| `requests` | 2.34.2 |
| `rustworkx` | 0.18.1 |
| `scipy-openblas32` | 0.3.34.481.3 |
| `tomlkit` | 0.15.2 |
| `typing_extensions` | 4.16.0 |

### 已满足，无需新增

| 包 | 当前 ds |
| --- | --- |
| `numpy` | 2.5.4 |
| `scipy` | 1.18.1 |
| `networkx` | 3.6.1 |
| `packaging` | 26.3 |

## 4. 建议安装方式

标准安装：

```powershell
D:\anaconda3\envs\des_qe_ds\python.exe -m pip install pennylane==0.45.1
```

该命令会拉取 `pennylane-lightning==0.45.0` 及其传递依赖。若希望严格复现参照环境，可同时钉：

```text
pennylane==0.45.1
pennylane-lightning==0.45.0
```

不建议用 `--no-deps` 绕过依赖；V1 虽只用 `default.qubit`，但缺少元数据依赖会留下不可复现的环境。

## 5. 风险与边界

- 当前只验证了“同 Python 版本下可导入”；尚未在 `des_qe_ds` 实际安装后跑门、梯度、期望值和 6 qubit 线路；
- 安装属于依赖变更，必须先获得用户同意，再同步环境、`requirements.txt`/可选量子依赖文件和 `AGENTS.md` 的版本表；
- 不在 `des_qe_pl` 继续正式实验；该环境仅作练习参照；
- V1 只需要 `default.qubit` 的 statevector 解析期望；`lightning.qubit` 不是本轮必需，但会作为标准依赖安装。

## 6. 待批准

1. 是否允许把 PennyLane 0.45.1 纳入 `des_qe_ds`；
2. 采用新增 `requirements-quantum.txt`，还是并入 `requirements-ds.txt`；
3. 是否接受 `pennylane-lightning==0.45.0` 作为依赖一并安装。
