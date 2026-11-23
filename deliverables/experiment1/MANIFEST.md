# 实验一交付清单

## 通俗导读（2026-11-22）

| 文件 | 说明 | SHA-256 |
| --- | --- | --- |
| `实验一通俗导读_2026-11-22.md` | 面向初学者的实验一导读（含数据处理与重建器参数说明），不新增结论、不替代正式报告 | 原始字节：`2725b93912fc0e66b930e9ea032f696778c4850f02ce8167e8f3f400ebe6a541`（`Get-FileHash`）；换行归一化：`c72f92648924ba0c0074a5a4bc7fa82bb3d3e39db2042b513e68e78dff63538a`（`qe.io.sha256_file_normalized`） |

> 两个哈希并存是**刻意**的：项目约定文本产物按 CRLF 归一化后取哈希（跨平台一致），而外部工具（`Get-FileHash`）取原始字节，两者必然不同。校验时按所用工具对号入座。

来源：`docs/experiment1/` 下 01/02/03 与 results 文件、`configs/metr_la_v2.yaml`、`configs/intel_lab_v1.yaml`；数字口径与正式报告一致，仅作解释性转述。

## 结果报告（2026-11-18）

| 文件 | 说明 | SHA-256 |
| --- | --- | --- |
| `实验一三数据集结果报告_2026-11-18.docx` | 三数据集结果报告（Word） | `f2dc8865483b143b43c58ea7d06a44847997bee95887be92de548c73b3e9b7a1` |
| `实验一三数据集结果报告_2026-11-18.pdf` | 三数据集结果报告（PDF） | `6115e4f65b6a447b6e9e8acbc009a56368fbe944d96697e017c46ce1c7dfacd8` |

来源：`docs/experiment1/03-实验一三数据集结果摘要.md` 与实验一冻结结果；版式参照 `deliverables/stage1/第一阶段整体实验报告.docx`。

## 完整报告（2026-11-17）

| 文件 | 说明 | SHA-256 |
| --- | --- | --- |
| `三数据集整体实验报告_2026-11-17.docx` | 完整协议与结果报告（Word；PDF 待转换） | `5c1307024d5d59313764bafa24dbd93397f607f4839d854ae104fb7611771663` |

- 身份清单：`experiments/exp1_dynamic_sensor_selection/MANIFEST.yaml`
- 冻结 tag：`experiment1-complete-2026-11-17`
- 实验一冻结后不得覆盖本目录文件；修改需建立新实验身份。
