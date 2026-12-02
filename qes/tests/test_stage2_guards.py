"""第二阶段守门测试：试跑参数识别、调参指标选择、合并 Holm 族。"""

from __future__ import annotations

from pathlib import Path

import yaml

from qe.registry import params_are_trial

ROOT = Path(__file__).resolve().parents[1]

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()


def test_complete_grid_is_not_trial() -> None:
    params = {"protocol": {"grid_complete": True, "trial": False}}
    assert params_are_trial(params) is False


def test_incomplete_grid_is_trial() -> None:
    assert params_are_trial({"protocol": {"grid_complete": False}}) is True
    assert params_are_trial({"protocol": {"trial": True}}) is True
    assert params_are_trial({"protocol": {"grid_complete": True, "trial": True}}) is True


def test_legacy_params_without_protocol_are_not_trial() -> None:
    assert params_are_trial({}) is False


def test_bay_uses_fixed_domain_metric_and_la_keeps_default() -> None:
    bay = yaml.safe_load((ROOT / "configs/experiment_bay_v2.yaml").read_text(encoding="utf-8"))
    la = yaml.safe_load((ROOT / "configs/experiment_la_v2.yaml").read_text(encoding="utf-8"))
    assert bay["reconstructor"]["tuning_metric"] == "network_fixed_mae"
    # METR-LA 历史行为：不写该字段，脚本默认用 mae
    assert "tuning_metric" not in la["reconstructor"]


def test_bay_data_protocol_uses_explicit_dates_and_keeps_isolated() -> None:
    cfg = yaml.safe_load((ROOT / "configs/pems_bay_v2.yaml").read_text(encoding="utf-8"))
    assert cfg["split"]["mode"] == "explicit_dates"
    assert cfg["split"]["train_end"] == "2017-05-06"
    assert cfg["split"]["val_end"] == "2017-05-24"
    assert cfg["graph"]["isolated_node_policy"] == "none"
