# 实验二配置目录

当前为预协议阶段，没有正式配置。

后续配置命名建议：

- `exp2_<dataset>_<purpose>.yaml`：数据构建、模型训练、评价；
- 每份配置包含 `experiment: exp2_quantum_sensor_selection`、输入身份、随机种子和输出目录；
- 不覆盖 `configs/` 下实验一配置；
- 配置哈希按项目约定归一化后记录在实验二 MANIFEST 中。

协议通过前不添加配置。
