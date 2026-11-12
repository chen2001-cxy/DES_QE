# 第一阶段交付包

| 文件 | 说明 |
| --- | --- |
| `第一阶段实验报告.docx` | 正式实验报告（由 `docs/19` 生成） |
| `第一阶段实验报告.pdf` | 同一文档的 PDF 导出 |
| `第一组实验结果.docx` | 结果文档（由 `docs/18` 生成） |
| `MANIFEST.md` | 本清单 |

## 内容概要

- 数据协议 v2（自然日 83/12/24、混合标准化、掉线处理）
- 冻结图拉普拉斯重建器（blend, α=0.05, β=0.6）
- 四档预算下 Random / Top-K / Greedy-static / Greedy 的固定分母 MAE
- 配对日块 Bootstrap + Holm（12 个主对比，p ≤ 7e−4）
- 局部组合效用初步结果（受限范围，初步负证据）

## 复现

见 `docs/18-第一组实验结果.md` 第 10 节；代码在 `scripts/`，环境见 `requirements.txt`。

## 来源

Markdown 源：`docs/19-第一阶段实验报告.md`、`docs/18-第一组实验结果.md`。
