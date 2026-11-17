# PEMS-BAY 高阶效用与集合学习结果（F-2 ~ F-5）

> 对应协议：[PEMS-BAY 高阶效用与集合学习扩展协议](../../stage2/PEMS-BAY高阶效用与集合学习扩展协议_草稿_2026-11-16.md)。
> 身份：数据 `724576f4…`、实验配置 `29e7bee1…`、参数 `a3d02d45…`；PEMS-BAY 配置 `38e3786e`（combination）/`20fd5d04`（high-order）/`7966de5a`（sets）。
> 单位：**原始速度单位（待核验）**。

## 1. 运行记录

| 步骤 | 实测 | 产物 |
| --- | --- | --- |
| `07` 全量（9 池 × 200 时刻 × 176 集合） | **84.6 s** | `reports/07_pemsbay_high_order_full_*_ff72423d.json/.npz`（float64 缓存） |
| `07b` 派生统计 | 数秒 | `reports/07b_derived_pemsbay_*_ff72423d_*.json` |
| `08` 共同历史（order=3、12 时刻、K=32） | **61.4 s** | `reports/08_pemsbay_shared_history_full_*_o3_t12_h2030.json` |
| `09` 缓存（432 上下文 × 176 集合） | **77.3 s** | `reports/09_set_cache_pemsbay_full_7966de5a_a3d02d45.npz` |
| `10` 训练（3 种子 × 60 epoch，cuda） | **34.9 s** | `reports/10_pemsbay_sets_c2_9f714a54.json` |
| `10b` 岭回归 + 逐日遗憾（两数据集） | 数秒 × 2 | `reports/10b_pemsbay_ridge.json`、`reports/10b_metrla_ridge.json` |
| `11` 池内对照 | 数秒 | `reports/11_pemsbay_pool_baselines.json` |

合计约 **4.5 min**。

## 2. 高阶效用（07 / 07b）

9 个池（BFS / random / scattered × 2026–2028），每池 10 节点；**9 个池均不含孤立节点**（`pool_isolation` 全为空），因此本轮无法比较“含/不含孤立节点”。

| 量 | PEMS-BAY | METR-LA（第一阶段） |
| --- | --- | --- |
| `I3` 有符号均值范围 | **7.3e−18 ~ 3.4e−17** | −7.2e−8 ~ 1.8e−6 |
| `I3 绝对值` 中位数 | 2.2e−16 | — |
| `I3 绝对值` P95 | ≤ 1.8e−15 | — |
| `I3 绝对值` 最大 | 7.1e−15 | 1.96e−3 |
| 超阈（0.001–0.1）计数 | **全部为 0** | 2/1 个超过 0.001，超过 0.01 为 0 |
| `I2` 逐样本最大绝对值 | 3.6e−15（07b，float64 缓存） | 1e−4–1e−5（第一阶段按 float32 缓存派生） |
| 随机遗憾尺度（同池同 K） | K=2：见 07b；K=3：0.027–0.041 | — |
| `I1` 边际 | 0.005–0.015 | 0.04–0.06 |

状态分层（PEMS-BAY）：normal −4.7e−18、fast_change +7.8e−17、congested −2.9e−17，均处浮点量级。

**解释**：PEMS-BAY 的 07 结果与 α=0 下的结构性可加一致；没有协议或实现异常的迹象。METR-LA 的“弱但非零”结论不受影响。

## 3. 共同历史（08）

- PEMS-BAY：`I3` 均值 **1.19e−16**、`mean|I3|` 3.41e−16、CI [−1.6e−17, 2.4e−16]；
- `I2` 均值 **−9.6e−17**、CI [−1.7e−16, −1.6e−18]；
- 数值上非严格为零，但幅度在 1e−16 量级，属浮点误差；不构成实质交互。

## 4. 集合学习（09–11）

### 4.1 预测误差（总体与分 K，三种子平均）

| 模型 | PEMS-BAY 总体 MAE | PEMS-BAY K=1 / 2 / 3 | METR-LA 总体 MAE | METR-LA K=1 / 2 / 3 |
| --- | --- | --- | --- | --- |
| Deep Sets | 0.01466 ± 0.00186 | 0.00746 / 0.01245 / 0.01622 | 0.05625 ± 0.00852 | 0.02721 / 0.04668 / 0.06273 |
| 加性（共同上下文） | 0.01599 ± 0.00177 | 0.00803 / 0.01320 / 0.01783 | 0.07334 ± 0.00243 | 0.03376 / 0.05898 / 0.08263 |
| 一阶＋二阶岭回归 | **0.01239** | 0.00916 / 0.01020 / 0.01358 | 0.05669 | 0.02026 / 0.03427 / 0.06860 |

**预测误差配对差（三种子）**：PEMS-BAY 上 Deep Sets − 加性 = **−0.00133**（Deep Sets 误差更低）；Deep Sets − 岭回归 = **+0.00227**（岭回归误差更低）。这是**预测 MAE** 的差，不是选择遗憾差。

### 4.2 核心模型的选择遗憾（三种子平均）

| 模型 | PEMS-BAY K=1 / 2 / 3 | METR-LA K=1 / 2 / 3（第一阶段冻结） |
| --- | --- | --- |
| Deep Sets | **0.01202 / 0.01612 / 0.01668** | 0.0408 / 0.0596 / 0.0700 |
| 加性（共同上下文） | 0.01288 / 0.01720 / 0.01778 | 0.0377 / 0.0545 / 0.0611 |
| 一阶＋二阶岭回归 | 0.01280 / 0.01692 / 0.01681 | 0.0352 / 0.0541 / 0.0638 |

PEMS-BAY 三种子平均下 **Deep Sets 遗憾最低**，但优势较小；METR-LA 上**加性/二阶更低**，Deep Sets 未领先。

### 4.3 规则对照（仅 seed=0，不能与上表混读）

`11` 的规则对照只使用 seed=0 的模型预测，仅用于与 Random / Top-K / 静态规则比较，**不得**与 4.1/4.2 的三种子核心结果放在同一核心表中。

| 方法 | PEMS-BAY K=1 / 2 / 3 | METR-LA K=1 / 2 / 3 |
| --- | --- | --- |
| Random | 0.01957 / 0.02817 / 0.03203 | 0.05475 / 0.08036 / 0.09342 |
| Top-K（变异性） | 0.01457 / 0.02217 / 0.02719 | 0.04687 / 0.06279 / 0.07725 |
| Greedy-static | 0.02140 / 0.02917 / 0.03394 | 0.04817 / 0.06633 / 0.08217 |

### 4.4 逐日选择遗憾与种子波动（PEMS-BAY，来自 10b）

| 日期 | Deep Sets K=1/2/3 | 加性 K=1/2/3 | 岭回归 K=1/2/3 | Deep Sets−加性（均值；种子符号） |
| --- | --- | --- | --- | --- |
| day10 | 0.01369 / 0.01654 / 0.01754 | 0.01359 / 0.01771 / 0.01887 | 0.01457 / 0.01702 / 0.01849 | +0.00010（+/−/−）；K=2 −0.00117（全负）；K=3 −0.00132（全负） |
| day11 | 0.01017 / 0.01693 / 0.01709 | 0.01162 / 0.01759 / 0.01850 | 0.01220 / 0.01778 / 0.01705 | K=1 −0.00144（+/−/+）；K=2 −0.00066（+/−/+）；K=3 −0.00141（−/−/+） |
| day12 | 0.01220 / 0.01489 / 0.01542 | 0.01345 / 0.01630 / 0.01597 | 0.01163 / 0.01598 / 0.01488 | K=1 −0.00125（−/−/+）；K=2 −0.00142（−/−/+）；K=3 −0.00055（+/−/−） |

逐日看，K=2/K=3 的 Deep Sets−加性多数日期与种子为负，但 **K=1 的种子符号不稳定**；逐日数值不改变“优势小且不稳”的判断。

### 4.5 选择遗憾配对差（PEMS-BAY，三种子）

| 对比 | K=1 | K=2 | K=3 | 种子稳定性 |
| --- | --- | --- | --- | --- |
| Deep Sets − 加性 | −0.00087 | −0.00108 | −0.00109 | K=1 符号不稳定；K=2/K=3 三种子全负 |
| Deep Sets − 岭回归 | −0.00078 | −0.00081 | −0.00012 | K=1/K=3 存在种子符号变化 |

负值表示 **Deep Sets 的遗憾更低**。综合两数据集：**尚无跨数据集稳定优势**。

## 5. 跨数据集对照（F-6）

| 模块 | PEMS-BAY | METR-LA | 对照方式 |
| --- | --- | --- | --- |
| 基础选择 | Greedy 四档固定分母 MAE 1.710/1.154/0.831/0.489，相对 Random 改善 10–23% | 3.300/2.582/2.086/1.393，改善 5–22% | 只看方向与相对改善 |
| 高阶效用 | `I3 绝对值` ~1e−15 及以下，超阈 0 | `I3 绝对值` 典型 1e−6，2/1 个超 0.001 | 分布与超阈比例 |
| 集合学习 | 三种子平均遗憾：Deep Sets 0.01202/0.01612/0.01668，加性 0.01288/0.01720/0.01778，岭回归 0.01280/0.01692/0.01681 | 冻结核心：Deep Sets 0.0408/0.0596/0.0700，加性 0.0377/0.0545/0.0611，二阶 0.0352/0.0541/0.0638 | 只看排序与相对尺度；排序随数据集、种子、K 变化 |
| 模型身份 | α=0、β=0.4、blend，无图耦合 | α=0.05、β=0.6、blend，有图耦合 | 记录身份 |
| 数据条件 | 325 节点、18 验证日、12 个缓存日、432 上下文 | 207 节点、12 验证日、414 上下文 | 记录条件 |

## 6. 量子方向判断（按协议 §8）

1. **高阶交互**：PEMS-BAY 严格可加，METR-LA 三阶很弱（1e−6 量级，2/1 个超最低阈值）→ **不满足**“两边稳定高阶交互、移除高阶会增加遗憾”的条件；
2. **集合排序**：两数据集都存在集合排序任务；经典模型之间的排序随数据集、种子与 K 变化，**尚无单一模型稳定占优**（PEMS-BAY 三种子平均 Deep Sets 略低，METR-LA 上加性/二阶更低）→ 若进入量子阶段，可开展**量子组合选择模型的受控比较**（比较选择遗憾与计算成本），而不是“量子高阶效用模型”；
3. 按协议：可以作受控探索，但**不能**表述为“数据证明需要量子高阶表达能力”；PQC 必须与加性、二阶、Deep Sets 及有竞争力的经典非线性模型使用相同信息、候选集合与调参资源比较。

## 7. 限制与待核验

- 单位仍未确认，所有幅度只在本数据集内有意义；
- 9 个池均未含孤立节点，孤立节点对池构造的影响未覆盖；
- PEMS-BAY 的 09 缓存**没有剔除上下文**（432 全部保留），与 LA 的 414 不同；原因是所选 12 个日期/时刻没有“全网无有效真值”的情况，属正常差异；
- 10 的逐日结果按日期标签（PEMS-BAY eval day10/11/12）记录；两数据集日标签编号口径不同，未做逐日跨数据集对比；
- Deep Sets 的种子间波动（PEMS-BAY ±0.0019、LA ±0.0085）相对模型差异不可忽略，结论应看配对差而非单点均值。

## 8. 复现

```powershell
python scripts/07_high_order_analysis.py --experiment configs/experiment_bay_v2.yaml --combination configs/combination_bay_v2.yaml --high-order configs/high_order_bay_v2.yaml
python scripts/08_shared_history.py --experiment configs/experiment_bay_v2.yaml --order 3 --timesteps 12 --history-seed 2030
python scripts/09_build_set_cache.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml
python scripts/10_train_sets.py --cache reports/09_set_cache_pemsbay_full_7966de5a_a3d02d45.npz --dataset pems-bay --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml --epochs 60 --device cuda
python scripts/10b_ridge_recompute.py --input reports/10_pemsbay_sets_c2_9f714a54.json --dataset pems-bay --sets-config configs/sets_bay_v2.yaml --out reports/10b_pemsbay_ridge.json
python scripts/10b_ridge_recompute.py --input reports/10_sets_c2_f47d2b8b.json --dataset metr-la --sets-config configs/sets_c.yaml --out reports/10b_metrla_ridge.json
python scripts/11_pool_baselines.py --experiment configs/experiment_bay_v2.yaml --sets-config configs/sets_bay_v2.yaml
```
