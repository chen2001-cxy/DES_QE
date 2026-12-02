"""时间划分、标准化与掩码。

三条硬约束：

1. 按时间顺序切分，绝不打乱，且切分先于任何统计量计算；
2. ``original_valid_mask``（原始数据是否可靠）与
   ``active_observation_mask``（策略本轮选了谁）是两件事，评价只用前者扣除后者；
3. 标准化参数只由训练集的有效值估计。

协议 v2（依据 11 月 12 日 GPT 结论）新增两个分支：
- 自然日对齐划分（83/12/24 天）；
- 混合标准化：逐节点减训练均值 + 训练段全局标准差。
两者都由配置选择，v1 行为保持不变。

阅读提示
--------
- 顺序不能反：先按时间切分，再只用训练段算均值/标准差/变异性。
- 混合标准化 = 逐节点训练均值 + 训练段全局标准差（默认 `raw` 口径 12.8371）。
- 缺失用 `isfinite & != 0` 判定；标准化后缺失写 0，原始缺失保持 NaN。
- `apply_scaler` 只对有效位置做变换，缺失位置保持 0，避免把"没读到"变成数值。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPLIT_NAMES = ("train", "val", "test")
DEFAULT_RATIOS: tuple[float, float, float] = (0.7, 0.1, 0.2)


@dataclass(frozen=True)
class TimeSplit:
    """按时间顺序的三段划分，区间为半开区间 [start, stop)。"""

    n: int
    ratios: tuple[float, float, float]
    train: slice
    val: slice
    test: slice

    def get(self, name: str) -> slice:
        if name not in SPLIT_NAMES:
            raise KeyError(f"未知划分 {name!r}，可选 {SPLIT_NAMES}")
        return getattr(self, name)

    def bounds(self) -> dict[str, list[int]]:
        return {name: [self.get(name).start, self.get(name).stop] for name in SPLIT_NAMES}

    def to_dict(self) -> dict:
        return {
            "n_steps": int(self.n),
            "ratios": [float(r) for r in self.ratios],
            "bounds": self.bounds(),
        }

    def check(self) -> None:
        """结构性自检：三段首尾相接、覆盖全部时间步、互不重叠。"""
        train, val, test = self.train, self.val, self.test
        assert train.start == 0, "训练段必须从 0 开始"
        assert train.stop == val.start, "训练段与验证段之间有空隙或重叠"
        assert val.stop == test.start, "验证段与测试段之间有空隙或重叠"
        assert test.stop == self.n, "测试段必须覆盖到最后一个时间步"
        for part in (train, val, test):
            assert part.stop > part.start, f"空划分：{part}"


def make_time_split(n: int, ratios: tuple[float, float, float] = DEFAULT_RATIOS) -> TimeSplit:
    """按比例做顺序切分，余数归入测试段（协议 v1）。"""
    if n <= 2:
        raise ValueError(f"时间步太少，无法三段划分：n={n}")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"比例之和必须为 1，收到 {ratios}")
    n_train = int(np.floor(n * ratios[0]))
    n_val = int(np.floor(n * ratios[1]))
    n_train = max(n_train, 1)
    n_val = max(n_val, 1)
    split = TimeSplit(
        n=int(n),
        ratios=tuple(float(r) for r in ratios),  # type: ignore[arg-type]
        train=slice(0, n_train),
        val=slice(n_train, n_train + n_val),
        test=slice(n_train + n_val, n),
    )
    split.check()
    return split


def make_day_aligned_split(
    n: int,
    steps_per_day: int,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
) -> TimeSplit:
    """按自然日对齐的顺序切分（协议 v2）。

    天先按比例取整（训练、验证各自四舍五入），剩余天全部给测试段；
    不足一天的时间步也归入测试段。每个边界都落在 00:00。
    """
    if steps_per_day <= 0:
        raise ValueError(f"steps_per_day 必须为正，收到 {steps_per_day}")
    n_days = n // steps_per_day
    if n_days < 3:
        raise ValueError(f"完整天数太少，无法三段划分：n_days={n_days}")
    n_train_days = max(int(round(ratios[0] * n_days)), 1)
    n_val_days = max(int(round(ratios[1] * n_days)), 1)
    if n_train_days + n_val_days >= n_days:
        raise ValueError(f"训练+验证天数占满了全部 {n_days} 天")

    train_stop = n_train_days * steps_per_day
    val_stop = (n_train_days + n_val_days) * steps_per_day
    split = TimeSplit(
        n=int(n),
        ratios=tuple(float(r) for r in ratios),  # type: ignore[arg-type]
        train=slice(0, train_stop),
        val=slice(train_stop, val_stop),
        test=slice(val_stop, n),
    )
    split.check()
    return split


def make_split_from_dates(
    timestamps,
    train_end: str,
    val_end: str,
) -> TimeSplit:
    """按**显式日期边界**做顺序划分（用于存在夏令时缺口的数据集）。

    参数
    ----
    timestamps : 时间戳序列（可转成 numpy datetime64[ns]）
    train_end  : 训练段最后一天的日期，包含（"YYYY-MM-DD"）
    val_end    : 验证段最后一天的日期，包含

    与 :func:`make_day_aligned_split` 的区别：本函数不对"每天固定 288 步"做假设，
    边界取"该日期最后一个时间步之后"的位置，因此 2017-03-12 只有 276 步也不会错位。
    边界必须落在 00:00（由调用方校验）。
    """
    ts = np.asarray(timestamps).astype("datetime64[ns]")
    days = ts.astype("datetime64[D]")
    n = int(days.size)
    if n < 3:
        raise ValueError(f"时间步太少，无法三段划分：n={n}")
    train_stop = int(np.searchsorted(days, np.datetime64(train_end), side="right"))
    val_stop = int(np.searchsorted(days, np.datetime64(val_end), side="right"))
    if not (0 < train_stop < val_stop < n):
        raise ValueError(
            f"日期边界非法：train_end={train_end}, val_end={val_end}, "
            f"train_stop={train_stop}, val_stop={val_stop}, n={n}"
        )
    split = TimeSplit(
        n=n,
        ratios=(train_stop / n, (val_stop - train_stop) / n, (n - val_stop) / n),
        train=slice(0, train_stop),
        val=slice(train_stop, val_stop),
        test=slice(val_stop, n),
    )
    split.check()
    return split


def original_valid_mask(values: np.ndarray, sentinel: float = 0.0) -> np.ndarray:
    """原始有效值掩码：有限且不等于哨兵值（METR-LA 中 0 表示缺失）。"""
    values = np.asarray(values, dtype=np.float64)
    return np.isfinite(values) & (values != sentinel)


# ------------------------------------------------------------------ 标准化
def fit_global_scaler(values: np.ndarray, valid: np.ndarray) -> dict:
    """只用给定掩码内的值估计全局 z-score 参数（总体标准差，ddof=0）。"""
    sample = np.asarray(values, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if sample.size == 0:
        raise ValueError("标准化样本为空：掩码内没有有效值")
    mean = float(sample.mean())
    std = float(sample.std(ddof=0))
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(f"标准化参数非法：mean={mean}, std={std}")
    return {
        "mode": "global",
        "mean": mean,
        "std": std,
        "n_values": int(sample.size),
        "ddof": 0,
        "scope": "train_split_valid_only",
    }


def fit_hybrid_scaler(values: np.ndarray, valid: np.ndarray, std_mode: str = "raw") -> dict:
    """混合标准化：逐节点训练均值 + 训练段全局标准差（协议 v2）。

    z = (x - mu_i) / sigma_global

    ``std_mode`` 决定 sigma_global 的口径：
    - ``raw``      ：训练段原始有效值的标准差（与 v1 的 std 同口径）；
    - ``centered`` ：先减去节点均值、再对全部有效值求合并标准差。

    两种口径只差一个全局缩放系数，会由后续的 alpha 网格等比例吸收；
    这里同时记录两者，便于复核。
    """
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        raise ValueError("标准化样本为空：掩码内没有有效值")

    counts = valid.sum(axis=0)
    sums = np.where(valid, values, 0.0).sum(axis=0)
    global_mean = float(values[valid].mean())
    node_mean = np.divide(sums, np.maximum(counts, 1))
    node_mean = np.where(counts > 0, node_mean, global_mean)

    raw_sample = values[valid]
    centered_sample = (values - node_mean)[valid]
    std_raw = float(raw_sample.std(ddof=0))
    std_centered = float(centered_sample.std(ddof=0))
    chosen = std_raw if std_mode == "raw" else std_centered
    if not np.isfinite(chosen) or chosen <= 0:
        raise ValueError(f"标准化参数非法：sigma_global={chosen}（std_mode={std_mode}）")

    return {
        "mode": "hybrid",
        "node_mean": [float(v) for v in node_mean],
        "global_std": chosen,
        "global_std_mode": std_mode,
        "global_std_raw": std_raw,
        "global_std_centered": std_centered,
        "n_values": int(raw_sample.size),
        "ddof": 0,
        "scope": "train_split_valid_only",
    }


def fit_scaler(values: np.ndarray, valid: np.ndarray, mode: str = "global", std_mode: str = "raw") -> dict:
    """按配置选择标准化口径。"""
    if mode == "global":
        return fit_global_scaler(values, valid)
    if mode == "hybrid":
        return fit_hybrid_scaler(values, valid, std_mode=std_mode)
    raise ValueError(f"未知标准化方式 {mode!r}，可选 global / hybrid")


def apply_scaler(values: np.ndarray, valid: np.ndarray, scaler: dict) -> np.ndarray:
    """标准化；缺失位置写 0，并保持 float32。"""
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    # 缺失位置保持 0（sentinel）：下游必须配合 valid_mask 使用，不能当成真实值 0
    out = np.zeros_like(values, dtype=np.float32)
    if scaler.get("mode") == "hybrid":
        node_mean = np.asarray(scaler["node_mean"], dtype=np.float64)
        sigma = float(scaler["global_std"])
        out[mask] = ((values - node_mean) / sigma)[mask].astype(np.float32)
    else:
        out[mask] = ((values - scaler["mean"]) / scaler["std"])[mask].astype(np.float32)
    return out


def inverse_scaler(values: np.ndarray, scaler: dict) -> np.ndarray:
    """还原到原始速度值（单位待核验）。"""
    values = np.asarray(values, dtype=np.float64)
    if scaler.get("mode") == "hybrid":
        node_mean = np.asarray(scaler["node_mean"], dtype=np.float64)
        return values * float(scaler["global_std"]) + node_mean
    return values * scaler["std"] + scaler["mean"]


def per_node_stats(values: np.ndarray, valid: np.ndarray) -> list[dict]:
    """逐节点有效值统计，仅用于审计与回退方案参考，不参与默认标准化。"""
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    records = []
    for node in range(values.shape[1]):
        column = values[:, node]
        mask = valid[:, node]
        sample = column[mask]
        records.append(
            {
                "node_index": node,
                "n_valid": int(mask.sum()),
                "missing_rate": round(float(1.0 - mask.mean()), 6),
                "mean": round(float(sample.mean()), 6) if sample.size else None,
                "std": round(float(sample.std(ddof=0)), 6) if sample.size else None,
                "min": round(float(sample.min()), 6) if sample.size else None,
                "max": round(float(sample.max()), 6) if sample.size else None,
            }
        )
    return records


def missing_summary(values: np.ndarray, valid: np.ndarray, split: TimeSplit) -> dict:
    """分段的缺失率、整步全零、以及评价覆盖情况。"""
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    stats = {}
    for name in SPLIT_NAMES:
        part = split.get(name)
        block = valid[part]
        n_steps = block.shape[0]
        per_node_counts = block.sum(axis=0)
        steps_with_cells = block.any(axis=1)
        stats[name] = {
            "steps": int(n_steps),
            "missing_rate": round(float(1.0 - block.mean()), 6),
            "n_valid_cells": int(block.sum()),
            "n_cells": int(block.size),
            "steps_all_missing": int(np.sum(~steps_with_cells)),
            "steps_with_at_least_one_valid": int(steps_with_cells.sum()),
            "nodes_all_missing": int(np.sum(~block.any(axis=0))),
            "per_node_valid_median": int(np.median(per_node_counts)),
            "per_node_valid_min": int(per_node_counts.min()),
            "per_node_missing_max": round(float(1.0 - per_node_counts.min() / max(n_steps, 1)), 6),
        }
    stats["overall"] = {
        "steps": int(valid.shape[0]),
        "missing_rate": round(float(1.0 - valid.mean()), 6),
        "n_valid_cells": int(valid.sum()),
        "n_cells": int(valid.size),
        "steps_all_missing": int(np.sum(~valid.any(axis=1))),
        "steps_with_at_least_one_valid": int(valid.any(axis=1).sum()),
        "nodes_all_missing": int(np.sum(~valid.any(axis=0))),
        "per_node_valid_median": int(np.median(valid.sum(axis=0))),
        "per_node_valid_min": int(valid.sum(axis=0).min()),
        "per_node_missing_max": round(float(1.0 - valid.sum(axis=0).min() / valid.shape[0]), 6),
    }
    return stats


def observation_mask(selected: np.ndarray, n_nodes: int) -> np.ndarray:
    """把本轮选中的节点下标转成 0/1 掩码。"""
    mask = np.zeros(n_nodes, dtype=bool)
    selected = np.asarray(selected, dtype=int)
    if selected.size and (selected.min() < 0 or selected.max() >= n_nodes):
        raise IndexError("选中节点下标越界")
    mask[selected] = True
    return mask


def evaluation_mask(valid_row: np.ndarray, observed_row: np.ndarray) -> np.ndarray:
    """可参与未观测节点误差计算的位置：原始有真值 且 本轮未被选中。"""
    return np.asarray(valid_row, dtype=bool) & ~np.asarray(observed_row, dtype=bool)


# ------------------------------------------------------------------ 自然日
def natural_day_labels(timestamps) -> np.ndarray:
    """把时间戳映射为按自然日期排序的整数标签（0,1,2,…）。

    与 ``step // steps_per_day`` 不同：断点日（如 2017-03-12 只有 276 步）
    不会让后续日期错位。用于日块 bootstrap、按日划分与日期分层。
    """
    stamps = list(timestamps)
    dates = [s.date() if hasattr(s, "date") else s for s in stamps]
    unique = sorted(set(dates))
    mapping = {d: i for i, d in enumerate(unique)}
    return np.asarray([mapping[d] for d in dates], dtype=np.int64)


def complete_day_ranges(timestamps) -> list[tuple[object, int, int]]:
    """返回每个“完整自然日”的 (日期, 起始行, 结束行[不含])，按时间升序。

    完整 = 该日行数等于所有日期中的最大行数（PEMS/METR 为 288）。
    """
    stamps = list(timestamps)
    labels = natural_day_labels(stamps)
    rows: list[tuple[object, int, int]] = []
    for label in range(int(labels.max()) + 1):
        idx = np.flatnonzero(labels == label)
        first = stamps[idx[0]]
        date = first.date() if hasattr(first, "date") else first
        rows.append((date, int(idx[0]), int(idx[-1]) + 1))
    expected = max(stop - start for _, start, stop in rows)
    return [(date, start, stop) for date, start, stop in rows if stop - start == expected]


def select_first_complete_dates(timestamps, n: int) -> list[tuple[object, int, int]]:
    """按时间顺序取前 ``n`` 个完整自然日；不足则报错（不自动换日）。"""
    days = complete_day_ranges(timestamps)
    if len(days) < n:
        raise ValueError(f"只有 {len(days)} 个完整自然日，需要 {n} 个")
    return days[:n]
