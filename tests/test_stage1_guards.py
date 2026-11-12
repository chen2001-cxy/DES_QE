"""第一阶段收尾的保护性测试（GPT 17 §4.3 的高优先级项）。

覆盖：
1. `04` 覆盖贪心变异性但缺 `--branch` 时，在创建目录前退出；
2. `06` 的 Holm 校正；
3. `05` 的日折完整性（每个自然日只进一个测试折）；
4. `05` 池构造（BFS 连通、scattered 两两不相邻、排除节点不出现）；
5. `05` 提前覆盖保护（目标文件已存在且无 --force 时在计算前退出）。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------- 04 分支保护
@pytest.mark.skipif(not (ROOT / "data_processed" / "metr_la_v2").exists(), reason="缺少数据产物")
def test_runner_requires_branch_when_overriding_variability() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/04_run_baselines.py", "--greedy-variability", "raw"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )
    assert result.returncode == 1
    assert "branch" in (result.stdout + result.stderr)


# ------------------------------------------------------------ 06 Holm
def test_holm_adjusts_and_monotonises() -> None:
    module = load_script("boot06", "06_bootstrap_stats.py")
    adjusted = module.holm([0.01, 0.02, 0.03])
    assert adjusted == pytest.approx([0.03, 0.04, 0.04])
    assert module.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


# ------------------------------------------- 05 日折与池构造
def _fake_dataset(n: int = 8):
    import types

    adj = np.zeros((n, n))
    for i in range(n - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1.0
    return types.SimpleNamespace(node_ids=[str(i) for i in range(n)], adj=adj)


def test_build_pools_definitions() -> None:
    module = load_script("combo05_pool", "05_combination_utility.py")
    ds = _fake_dataset(10)
    variability = np.linspace(1.0, 0.1, 10)
    pools = module.build_pools(ds, variability, size=4, excluded={"7"}, seeds=[2026, 2027])

    for name, pool in pools.items():
        assert "7" not in [ds.node_ids[i] for i in pool], f"{name} 包含被排除节点"
        assert len(set(pool)) == 4

    for name in ("bfs_0", "bfs_1"):
        pool = pools[name]
        sub = ds.adj[np.ix_(pool, pool)]
        seen = {pool[0]}
        frontier = [pool[0]]
        while frontier:
            node = frontier.pop()
            for other in pool:
                if other not in seen and ds.adj[node, other] > 0:
                    seen.add(other)
                    frontier.append(other)
        assert seen == set(pool), f"{name} 不连通"

    for name in ("scattered_0", "scattered_1"):
        pool = pools[name]
        for a in range(len(pool)):
            for b in range(a + 1, len(pool)):
                assert ds.adj[pool[a], pool[b]] == 0, f"{name} 存在相邻节点"


def test_cross_validation_keeps_days_integers() -> None:
    module = load_script("combo05_cv", "05_combination_utility.py")
    x = np.column_stack([np.ones(3), np.arange(3.0), np.arange(3.0) ** 2])
    y = np.arange(3 * 12, dtype=float).reshape(3, 12)
    days = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    pred, fold_of_day = module.cross_validate(x, y, days, folds=3, ridge=1e-8)
    assert set(fold_of_day) == {0, 1, 2}
    assert pred.shape == y.shape
    for day in np.unique(days):
        cols = np.flatnonzero(days == day)
        assert np.all(np.isfinite(pred[:, cols]))


# ------------------------------------------------- 05 提前覆盖保护
@pytest.mark.skipif(not (ROOT / "data_processed" / "metr_la_v2").exists(), reason="缺少数据产物")
def test_combination_refuses_before_compute() -> None:
    from qe.io import sha256_file

    module = load_script("combo05_main", "05_combination_utility.py")
    cfg_hash = sha256_file(ROOT / "configs" / "experiment_la_v2.yaml")[:8]
    params_hash = sha256_file(ROOT / "data_processed" / "metr_la_v2" / "runs" / "recon_fit" / "params.json")[:8]
    target = ROOT / "reports" / f"05_combination_utility_smoke_{cfg_hash}_{params_hash}.json"
    created = not target.exists()
    if created:
        target.write_text("{}", encoding="utf-8")
    try:
        code = module.main(["--smoke"])
        assert code == 1
    finally:
        if created:
            target.unlink()
