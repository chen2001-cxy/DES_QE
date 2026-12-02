"""G-1：Intel Lab 解析、分箱、图与配置契约的单元测试。"""

from __future__ import annotations

import gzip
import shutil
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import intel_lab  # noqa: E402

START = datetime(2004, 2, 29)


@pytest.fixture
def workdir():
    path = ROOT / "tmp" / f"intel_lab_test_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _write_gz(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "data.txt.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(line + "\n")
    return path


def test_parse_time_with_and_without_fraction():
    assert intel_lab._parse_time("2004-03-01", "00:00:00") == datetime(2004, 3, 1)
    assert intel_lab._parse_time("2004-03-01", "00:00:00.123456") == datetime(
        2004, 3, 1, 0, 0, 0, 123456
    )


def test_connectivity_skips_malformed_rows(workdir: Path):
    path = workdir / "conn.txt"
    path.write_text(" 1 2 0.5\n 0 31\n 2 1 0.25\n", encoding="utf-8")
    edges, bad = intel_lab.load_connectivity(path)
    assert bad == 1
    assert edges == [(1, 2, 0.5), (2, 1, 0.25)]


def test_build_values_median_sentinel_and_empty_bins(workdir: Path):
    lines = [
        "2004-02-29 00:00:01.000000 1 1 10.0 30 40 2.5",
        "2004-02-29 00:01:02.000000 2 1 12.0 30 40 2.5",
        "2004-02-29 00:02:03.000000 3 1 11.0 30 40 2.5",
        "2004-02-29 00:03:04.000000 4 1 122.153 30 40 2.5",
        "2004-02-29 00:04:05.000000 5 2 20.0 30 40 2.5",
    ]
    path = _write_gz(workdir, lines)
    values, valid, audit = intel_lab.build_values(path, [1, 2], START, steps=3)
    assert values.shape == (3, 2)
    # 节点 1 的第 0 格有 10/12/11（122.153 被删），中位数 11；节点 2 第 0 格为 20
    assert values[0, 0] == pytest.approx(11.0)
    assert values[0, 1] == pytest.approx(20.0)
    # 后续空格保留为 NaN，不插值
    assert np.isnan(values[1:]).all()
    assert valid.sum() == 2
    assert audit["sentinel_dropped"] == 1


def test_empty_fields_and_crlf(workdir: Path):
    path = workdir / "data.txt.gz"
    lines = [
        "2004-02-29 00:00:01.000000 1 1 10.0 30  2.5",
        "2004-02-29 00:00:02.000000 2 1 16.0   2.5",
        "2004-02-29 00:06:00.000000 3 1  30 40 2.5",
        "2004-02-29 00:06:01.000000 4 1 20.0 30 40 2.5",
    ]
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        for line in lines[:-1]:
            handle.write(line + "\n")
        handle.write(lines[-1] + "\r\n")
    values, valid, audit = intel_lab.build_values(path, [1], START, steps=2)
    # light 为空、voltage 存在：温度仍可读；温度为空的行被丢弃；连续空字段仍是 8 列
    assert values[0, 0] == pytest.approx(13.0)
    assert values[1, 0] == pytest.approx(20.0)
    assert audit["empty_or_bad_dropped"] == 1


def test_sentinel_is_config_driven(workdir: Path):
    lines = [
        "2004-02-29 00:00:01.000000 1 1 99.9 30 40 2.5",
        "2004-02-29 00:00:02.000000 2 1 122.153 30 40 2.5",
    ]
    path = _write_gz(workdir, lines)
    values, _, audit = intel_lab.build_values(path, [1], START, steps=1, sentinel="99.9")
    assert np.isnan(values[0, 0]) or values[0, 0] == pytest.approx(122.153)
    assert audit["sentinel_dropped"] == 1


def test_bin_boundary_is_left_closed(workdir: Path):
    lines = [
        "2004-02-29 00:04:59.999999 1 1 10.0 30 40 2.5",
        "2004-02-29 00:05:00.000000 2 1 20.0 30 40 2.5",
    ]
    path = _write_gz(workdir, lines)
    values, _, _ = intel_lab.build_values(path, [1], START, steps=3)
    assert values[0, 0] == pytest.approx(10.0)
    assert values[1, 0] == pytest.approx(20.0)


def test_config_contract():
    cfg = yaml.safe_load((ROOT / "configs/intel_lab_v1.yaml").read_text(encoding="utf-8"))
    assert cfg["dataset"] == "intel_lab"
    assert cfg["window"]["days"] * cfg["window"]["steps_per_day"] == 6624
    assert cfg["split"]["train_steps"] == 3744
    assert cfg["split"]["val_steps"] == 1152
    assert cfg["split"]["test_steps"] == 1728
    assert cfg["nodes"]["exclude"] == [5, 28]
    assert cfg["units"]["value"] == "degC"
    assert cfg["units"]["coordinate"] == "m"
    assert cfg["units"]["weight"] == "transmission_success_probability"
    assert cfg["aggregation"]["bin_seconds"] == 300
    assert cfg["graph"]["symmetrize"] == "max"


def test_built_dataset_contract_if_present():
    path = ROOT / "data_processed/intel_lab_v1/dataset.npz"
    if not path.exists():
        pytest.skip("G-1 产物未生成")
    data = np.load(path)
    assert data["values"].shape == (6624, 52)
    assert data["valid_mask"].shape == (6624, 52)
    assert data["node_ids"].shape == (52,)
    assert list(data["node_ids"]) == [n for n in range(1, 55) if n not in (5, 28)]
    assert np.isfinite(data["values"]).all()
    assert np.isnan(data["values_raw"][~data["valid_mask"]]).all()
    allowed = np.load(ROOT / "data_processed/intel_lab_v1/node_allowed_for_combination.npy")
    assert allowed.shape == (52,) and allowed.all()


def test_dense_scattered_pool_fills_and_sparse_keeps_behavior():
    import importlib.util
    import types
    import numpy as np

    spec = importlib.util.spec_from_file_location("combo05", ROOT / "scripts/experiment1/05_combination_utility.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class DS:
        node_ids = np.arange(20)
        adj = np.ones((20, 20), dtype=np.float64)
        node_is_isolated = np.zeros(20, dtype=bool)

    variability = np.linspace(1.0, 0.1, 20)
    pools = mod.build_pools(DS(), variability, 10, set(), [2026])
    assert len(pools["scattered_0"]) == 10
    assert len(set(pools["scattered_0"])) == 10

    # 稀疏图：7 个互不相连的三角形，最大独立集 7 < 10，不触发补齐。
    n = 21
    sparse_adj = np.zeros((n, n), dtype=np.float64)
    for base in range(0, n, 3):
        for a in (base, base + 1, base + 2):
            for b in (base, base + 1, base + 2):
                if a != b:
                    sparse_adj[a, b] = 1.0

    class Sparse:
        node_ids = np.arange(n)
        adj = sparse_adj
        node_is_isolated = np.zeros(n, dtype=bool)

    sparse_pools = mod.build_pools(Sparse(), np.linspace(1.0, 0.1, n), 10, set(), [2026])
    assert sparse_pools["scattered_0"] == [0, 3, 6, 9, 12, 15, 18]
