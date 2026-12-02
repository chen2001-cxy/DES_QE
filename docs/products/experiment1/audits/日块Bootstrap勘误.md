# 日块 Bootstrap 实现勘误（2026-11-16）

> 性质：**既有实现的纠错**，不是新增研究要求。冻结原件不覆盖；第一阶段轨迹不重跑。
> 影响对象：`06_bootstrap_stats.py` 的日块重采样；第一阶段的 06 结果与第二阶段 PEMS-BAY 的首轮 06 结果。

## 1. 错误

旧实现把**日期索引**直接与每日误差做矩阵乘法：

```python
weights = rng.integers(0, n_days, size=(B, n_days))   # 日期编号
resampled = weights @ day_num / (weights @ day_den)    # 错误：把编号当成了抽中次数
```

示例：每日分子 `[10, 20, 100]`、索引 `[0, 0, 2]`。正确重采样是取第 0、0、2 日再求和 → `(10+10+100)/3 = 40`；
旧写法算出的分子是 `0×10 + 0×20 + 2×100 = 200`，再除以 `0+0+2 = 2`，**最终得到 100**（正确为 40）。
因此旧 CI 的宽度与 p 值都不代表正确的日块 bootstrap。

## 2. 修复

- 新增 `src/qe/stats.py::resample_day_blocks(num, den, indices)`：按索引取出每日分子/分母后求和；
- `06` 改用该函数，仍保持“同一预算内所有方法共享同一组日期索引”；
- **两个数据集的重采样口径不同**：PEMS-BAY 修正版跨预算共享日期（`dates_shared_across_budgets=true`）；METR-LA 修正版保留历史协议，逐预算独立抽样（`false`）。勘误不改变各自的抽样范围，只修正“索引如何用于求和”。
- 新增 `tests/test_bootstrap_resample.py`：
  - 手算案例 `[10,20,100]` → 40；
  - 含分母的手算案例；
  - 旧写法确实错误的回归断言；
  - “索引抽样”与“频数矩阵”两种实现一致（1000 次 × 37 天随机案例）。

测试总数：**86 passed + 2 skipped**。

## 3. 影响范围

| 数据集 | 旧结论 | 修正后 | 处置 |
| --- | --- | --- | --- |
| PEMS-BAY（第二阶段） | CI 宽度偏窄约 1.7–1.8 倍；p 值全在 bootstrap 下限 3.0e−04 | CI 变宽；p 仍为 3.0e−04；12 比较合并 Holm 仍为 0.0012 | 旧文件保留，修正版另存 |
| METR-LA（第一阶段） | 报告写“12 个主对比 Holm 后 p ≤ 7e−4” | **修正后最大 p_holm = 0.0423**（50% 档 Greedy vs Top-K，旧值 7.0e−04）；其余 11 个仍为 3.0e−04；12 个对比仍全部 < 0.05；CI 变宽约 1.6 倍 | 冻结原件不动、不改写报告正文；本勘误单独登记 |

说明：

- 点估计（固定分母 MAE）不受影响，因为它不经过重采样；受影响的是 CI 与 p 值。
- 第一阶段的 04 轨迹与 06 的输入数组均未改动，本轮**只重算统计**，没有重跑 81 分钟的基线实验。
- 旧 06 文件保持原样，仅作溯源；后续引用一律使用带 `_bootstrap_fixed` 后缀的修正版。

## 4. 修正版产物

| 数据集 | 修正版 |
| --- | --- |
| METR-LA | `reports/06_bootstrap_stats_full_06eab3e7_f0603f42_cd5bfabf_bootstrap_fixed.json` |
| PEMS-BAY | `reports/06_bootstrap_stats_pems_bay_full_724576f4_29e7bee1_a3d02d45_bootstrap_fixed.json` |

两者的点估计自校验、104 个产物的 sha256 清单校验均通过。

## 5. 第一阶段表述调整（不覆盖原件）

- 原表述：“12 个主对比 Holm 后 p ≤ 7e−4”；
- 修正后应写：“12 个主对比 Holm 后全部 p < 0.05，最大 p = 0.042（50% 档 vs Top-K）”；
- 第一阶段整体报告与交付物**保持冻结**，此差异以本勘误与状态的台账为准，待用户决定是否另发修订说明。

## 6. 复现

```powershell
# 第二阶段（使用已有轨迹，不重跑 04）
python scripts/06_bootstrap_stats.py --dataset pems-bay `
  --out reports/06_bootstrap_stats_pems_bay_full_724576f4_29e7bee1_a3d02d45_bootstrap_fixed.json --force

# 第一阶段影响核对（只读既有 04 产物）
python scripts/06_bootstrap_stats.py --dataset metr-la `
  --out reports/06_bootstrap_stats_full_06eab3e7_f0603f42_cd5bfabf_bootstrap_fixed.json --force
```
