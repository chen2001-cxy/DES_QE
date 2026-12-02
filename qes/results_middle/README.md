# 机器结果与中间产物

实验运行生成的机器可读结果按用途保存在这里。目录搬迁只改变存放位置，不改变冻结结果的生成身份。

| 目录 | 内容 | 查阅入口 |
| --- | --- | --- |
| [`reports/`](reports/README.md) | 基线汇总、诊断、缓存索引、实验二评价和实验三参照轨迹 | 各实验归档 MANIFEST 与本目录的 reports 索引 |
| `runs/experiment2/` | 实验二模型、训练和评价的运行产物 | [`docs/recurrence/exp2_quantum_sensor_selection/`](../../docs/recurrence/exp2_quantum_sensor_selection/) |

`reports/experiment3/` 中的固定时段切换是探索参照，不是正式实验三结果。原有 `reports/`、`runs/` 相对路径由 `qe.paths.RepoRoot` 映射到本目录。临时调试文件在已忽略的 `qes/tmp/`，正式可核验产物应保留在当前目录并登记身份。
