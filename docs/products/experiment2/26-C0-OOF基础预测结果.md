# C0 OOF 基础预测结果

> 状态：3 seeds × 3 folds OOF M6 已完成并拼接；未训练经典/量子残差头，评价段关闭。

## 1. 运行

```text
OOF M6: 9 个模型
seeds: 0, 1, 2
folds: fold1, fold2, fold3
epochs: 每个 150，固定，无 early stopping
开始: 2026-11-26 18:36:16
结束: 2026-11-26 18:46:16
墙钟: 约 10 min
```

每个折的拟合/预测上下文：

```text
fold1: fit days 2–5 / predict days 0–1
fold2: fit days 0–1,4–5 / predict days 2–3
fold3: fit days 0–3 / predict days 4–5
```

每折：

- 144 个拟合上下文；
- 72 个预测上下文；
- 只用拟合日计算 16 维节点特征 `z_mean/z_std` 和标签 `label_scale`；
- 预测折只做变换。

## 2. 产物

| 项 | 路径 / SHA |
| --- | --- |
| OOF manifest | `runs/experiment2/c0/oof/oof_manifest.json` |
| manifest SHA | `d04b95de7b9af66894321801910585ca03860d6abf0a035dfb359a7346cfb25e` |
| seed0 OOF | `oof_seed0.npz` · `2c6552a0477da2ee5948a59459dd99df68f86ea7a3dc9f2f9f8e011229480a04` |
| seed1 OOF | `oof_seed1.npz` · `183ff1b25f54a9400da6dd3cebf062742fdd9ce59f091e63fd8c276ee0601100` |
| seed2 OOF | `oof_seed2.npz` · `09c6502e5a59a9aa28eb13d81606a546ec55556a35be25865c62aa90e42a806e` |

每个 seed：

```text
base_raw           216 × 176
labels_raw         216 × 176
residual_raw_all   216 × 176
residual_train     216 × 176
```

校验：

- `base_raw` 全部有限，无 NaN；
- `residual_raw_all` 全部有限；
- `residual_train` 只在 seen & nonempty 域非零；
- 空集残差严格为 0；
- 三个 seed 都完整覆盖训练上下文 216 个；
- assembler 重新核对了每折 metrics、predictions、model、preprocess、identity 的 SHA；
- `evaluation_labels_used=false`；
- `evaluation_predictions_used=false`。

## 3. 标准化职责

已明确分开：

1. OOF M6：每折独立拟合 16 维节点特征 `z_mean/z_std` 和标签 `label_scale`；
2. 残差头：三折 OOF 拼接完成后，用全部 216 个训练上下文的 seen & nonempty 样本拟合统一六维 scaler；
3. 验证段只使用上述残差 scaler 做变换。

## 4. 当前边界

未做：

- 经典 Ridge/MLP 残差探针；
- C0 可学性 gate；
- 量子残差训练；
- 评价段读取；
- L2。

下一步才是训练经典残差探针并判断残差是否可学；OOF 完成不等于残差有效。
