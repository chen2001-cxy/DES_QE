# 实验二配置目录

实验二配置按实验阶段和身份分开，不得互相替代：

| 文件 | 用途 | 状态 |
| --- | --- | --- |
| `pqc_v1.yaml` | METR-LA PQC V1 训练与评价配置 | 已使用并冻结；不再重跑 |
| `qk0.yaml` | QK-0 量子核验证配置 | 已使用；QK-1 不启动 |
| `a2_smoke.yaml` | A2-1 最小实现 smoke | 历史检查点 |
| `a2_formal.yaml` | A2-2 正式 48-run 训练与验证选模 | 已运行；L1 未通过 |
| `c0_residual.yaml` | 路线 C 的 C0 残差诊断 | OOF、Ridge/MLP 探针完成；C0 gate 未通过 |

约定：

- 输入身份（缓存、图、清单）必须在配置中写 SHA-256；
- 运行身份进入仓库根目录下的 `qes/results_middle/runs/experiment2/`，不得覆盖已有完整产物；
- 评价段只在协议允许时打开；
- 配置哈希按项目约定归一化后写入运行身份和结果清单；
- `c0_residual.yaml` 中 OOF M6 的逐折预处理与最终残差头六维 scaler 必须分开，不能混用。
