"""实验三固定时段切换脚本的预算参数校验测试。

脚本文件名以数字开头，不能直接 import，这里用 importlib 按路径加载。
``--budgets`` 只允许实验一冻结四档 {0.1, 0.2, 0.3, 0.5} 的非重复子集；
否则 0.104 会按 22 个节点执行却与 21 个节点的冻结轨迹对照。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()


def load_script_module():
    path = ROOT / "scripts" / "experiment3" / "01_fixed_window_switch.py"
    spec = importlib.util.spec_from_file_location("exp3_fixed_window_switch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_script_module()


def test_default_four_budgets_pass() -> None:
    assert MODULE.validate_budgets([0.5, 0.1, 0.3, 0.2]) == [0.1, 0.2, 0.3, 0.5]
    assert MODULE.validate_budgets(MODULE.FROZEN_BUDGETS) == [0.1, 0.2, 0.3, 0.5]


def test_subset_is_allowed() -> None:
    assert MODULE.validate_budgets([0.5, 0.1]) == [0.1, 0.5]


def test_duplicate_budget_is_rejected() -> None:
    with pytest.raises(ValueError):
        MODULE.validate_budgets([0.1, 0.1])


def test_non_frozen_budget_is_rejected() -> None:
    with pytest.raises(ValueError):
        MODULE.validate_budgets([0.104])
    with pytest.raises(ValueError):
        MODULE.validate_budgets([0.1, 0.4])


def test_rounding_is_not_accepted() -> None:
    """0.10001 四舍五入后是 0.1，但原值不同，必须拒绝。"""
    with pytest.raises(ValueError):
        MODULE.validate_budgets([0.10001])
    with pytest.raises(ValueError):
        MODULE.validate_budgets([0.1, 0.20001])


def test_config_requires_exactly_four_distinct_levels() -> None:
    assert MODULE.validate_configured_budgets([0.5, 0.1, 0.3, 0.2]) == [0.1, 0.2, 0.3, 0.5]
    with pytest.raises(ValueError):
        MODULE.validate_configured_budgets([0.1, 0.2, 0.3, 0.5, 0.5])
    with pytest.raises(ValueError):
        MODULE.validate_configured_budgets([0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        MODULE.validate_configured_budgets([0.1, 0.2, 0.3, 0.4])


def test_empty_budget_is_rejected() -> None:
    with pytest.raises(ValueError):
        MODULE.validate_budgets([])
