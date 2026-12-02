"""实验身份与溯源的测试：哈希校验、汇总标签、运行目录、完整任务指标。

对应 2026-11-12 复查第 3 节：输出保护与指纹必须有自动化测试，不能只靠人工验证。
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

from qe.metrics import fixed_domain_task_mae
from qe.io import sha256_file
from qe.registry import (
    greedy_options,
    make_run_id,
    summary_tag,
    verify_config_hash,
    verify_data_artifacts,
    verify_data_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()


@pytest.fixture
def workdir() -> Path:
    """工作区内的临时目录（pytest 的 tmp_path 落在系统临时区，会被沙箱拒绝）。"""
    path = ROOT / "tests" / f"_tmp_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


# ------------------------------------------------------------------ 哈希校验
def test_config_hash_matches(workdir: Path) -> None:
    config = workdir / "exp.yaml"
    config.write_text("a: 1\n", encoding="utf-8")
    from qe.io import sha256_file

    ok, message = verify_config_hash(sha256_file(config), config)
    assert ok and "一致" in message


def test_config_hash_mismatch_is_rejected(workdir: Path) -> None:
    config = workdir / "exp.yaml"
    config.write_text("a: 1\n", encoding="utf-8")
    ok, message = verify_config_hash("deadbeef" * 8, config)
    assert not ok and "不一致" in message


def test_missing_recorded_hash_is_rejected(workdir: Path) -> None:
    config = workdir / "exp.yaml"
    config.write_text("a: 1\n", encoding="utf-8")
    ok, message = verify_config_hash(None, config)
    assert not ok and "没有记录" in message


# ------------------------------------------------------------ 标签与运行目录
def test_summary_tag_full_and_partial() -> None:
    configured = [0.1, 0.2, 0.3, 0.5]
    assert summary_tag(configured, configured) == ""
    assert summary_tag([0.2], configured) == "_partial_b20"
    assert summary_tag([0.1, 0.5], configured) == "_partial_b10_b50"


def test_run_id_is_deterministic_and_distinct() -> None:
    a = make_run_id("d" * 64, "a" * 64, "b" * 64, "")
    b = make_run_id("d" * 64, "a" * 64, "b" * 64, "")
    c = make_run_id("d" * 64, "a" * 64, "b" * 64, "_partial_b20")
    d = make_run_id("e" * 64, "a" * 64, "b" * 64, "")
    assert a == b
    assert a.startswith("full_")
    assert c.startswith("partial_b20_")
    assert a != c and a != d
    assert a.count("_") == 3  # full + 三段哈希


# --------------------------------------------------------------- 完整任务指标
def test_fixed_domain_task_mae_keeps_denominator() -> None:
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    truth = np.array([0.0, 0.0, 0.0, 0.0])
    domain = np.ones(4, dtype=bool)
    selected = np.array([True, False, False, False])

    # 分母是 4（含被选中的 0 号），分子 2+3+4=9
    assert fixed_domain_task_mae(pred, truth, domain, selected) == pytest.approx(9 / 4)
    # 与"只算未选中节点"的口径不同：后者是 9/3
    assert fixed_domain_task_mae(pred, truth, domain, selected) != pytest.approx(9 / 3)
    assert fixed_domain_task_mae(pred, truth, np.zeros(4, dtype=bool), selected) is None


# ------------------------------------------------- 集成：哈希不一致时拒绝运行
@pytest.mark.skipif(
    not (ROOT / "data_processed" / "metr_la_v2" / "runs" / "recon_fit" / "params.json").exists(),
    reason="缺少冻结参数",
)
def test_runner_refuses_when_config_changed(workdir: Path) -> None:
    """改一个字节的实验配置，04 必须在读数据之前就拒绝运行。"""
    source = ROOT / "configs" / "experiment_la_v2.yaml"
    tampered = workdir / "experiment_la_v2.yaml"
    tampered.write_text(source.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "qes/scripts/experiment1/04_run_baselines.py", "--config", str(tampered)],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )
    assert result.returncode == 1
    assert "不一致" in result.stderr or "不一致" in result.stdout


# --------------------------------------------------------------- 配置接线
def test_greedy_options_maps_config() -> None:
    default = greedy_options({})
    assert default == {"mode": "staleness", "rho": 0.9}

    custom = greedy_options({"greedy_weighting": "activity", "activity_rho": 0.5})
    assert custom == {"mode": "activity", "rho": 0.5}


# --------------------------------------------------------- 数据产物校验
def _make_dataset(workdir: Path, payload: bytes = b"abc") -> Path:
    ds = workdir / "processed"
    ds.mkdir(parents=True)
    (ds / "a.npy").write_bytes(payload)
    meta = {"artifacts": [{"path": "a.npy", "sha256": sha256_file(ds / "a.npy")}]}
    (ds / "dataset_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return ds


def test_verify_data_artifacts_ok(workdir: Path) -> None:
    ds = _make_dataset(workdir)
    ok, message, fingerprint = verify_data_artifacts(ds)
    assert ok and len(fingerprint) == 64


def test_verify_data_artifacts_detects_tampering(workdir: Path) -> None:
    ds = _make_dataset(workdir)
    (ds / "a.npy").write_bytes(b"changed")
    ok, message, fingerprint = verify_data_artifacts(ds)
    assert not ok and "哈希不符" in message and fingerprint == ""


def test_verify_data_artifacts_detects_missing_file(workdir: Path) -> None:
    ds = _make_dataset(workdir)
    (ds / "a.npy").unlink()
    ok, message, _ = verify_data_artifacts(ds)
    assert not ok and "缺失" in message


def test_verify_data_artifacts_rejects_empty_manifest(workdir: Path) -> None:
    ds = workdir / "processed"
    ds.mkdir(parents=True)
    (ds / "dataset_meta.json").write_text(json.dumps({"artifacts": []}), encoding="utf-8")
    ok, message, _ = verify_data_artifacts(ds)
    assert not ok and "为空" in message


# ------------------------------------------------------------ 旧参数归档
def _load_fit_script():
    spec = importlib.util.spec_from_file_location(
        "fit03", ROOT / "scripts" / "experiment1" / "03_fit_reconstructor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_fit_dir(workdir: Path, config_hash: str):
    fit = workdir / "runs" / "recon_fit"
    fit.mkdir(parents=True)
    (fit / "params.json").write_text(
        json.dumps({"config_sha256": config_hash, "chosen": {"alpha": 0.1}}), encoding="utf-8"
    )
    (fit / "climatology.npy").write_bytes(b"climo")
    return fit


def test_archive_marks_old_snapshot_unavailable(workdir: Path) -> None:
    module = _load_fit_script()
    old_hash = "a" * 64
    fit = _make_fit_dir(workdir, old_hash)
    config = workdir / "exp.yaml"
    config.write_text("alpha: 1\n", encoding="utf-8")
    runs_root = workdir / "runs"
    params_hash = sha256_file(fit / "params.json")

    for name, recorded in (("full_old", params_hash), ("full_new", "other")):
        run = runs_root / "baselines" / name
        run.mkdir(parents=True)
        (run / "b10_greedy.json").write_text(
            json.dumps({"fingerprints": {"recon_params_sha256": recorded}}), encoding="utf-8"
        )

    info = module.archive_previous(fit, config, runs_root)
    assert info is not None and info["old_config_snapshot_available"] is False

    dest = ROOT / info["dir"]
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    names = {f["name"] for f in manifest["files"]}
    assert "current_config_at_archive.yaml" in names
    assert "experiment_config.yaml" not in names
    assert manifest["old_config_sha256"] == old_hash
    assert manifest["current_config_sha256"] == sha256_file(config)
    assert [r["run"] for r in manifest["baseline_runs"]] == ["full_old"]
    for item in manifest["files"]:
        assert item["bytes"] > 0
        assert sha256_file(dest / item["name"]) == item["sha256"]


def test_archive_keeps_snapshot_when_hashes_match(workdir: Path) -> None:
    module = _load_fit_script()
    config = workdir / "exp.yaml"
    config.write_text("alpha: 1\n", encoding="utf-8")
    fit = _make_fit_dir(workdir, sha256_file(config))
    runs_root = workdir / "runs"

    info = module.archive_previous(fit, config, runs_root)
    assert info is not None and info["old_config_snapshot_available"] is True
    dest = ROOT / info["dir"]
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert "experiment_config.yaml" in {f["name"] for f in manifest["files"]}


# ------------------------------------------------- 数据指纹一致性链
def test_data_fingerprint_matches(workdir: Path) -> None:
    ds = _make_dataset(workdir)
    _, _, fingerprint = verify_data_artifacts(ds)
    ok, message, current = verify_data_fingerprint(fingerprint, ds)
    assert ok and current == fingerprint and "一致" in message


def test_data_fingerprint_missing_is_rejected(workdir: Path) -> None:
    ds = _make_dataset(workdir)
    ok, message, _ = verify_data_fingerprint(None, ds)
    assert not ok and "没有记录" in message


def test_data_fingerprint_mismatch_is_rejected(workdir: Path) -> None:
    ds = _make_dataset(workdir)
    ok, message, _ = verify_data_fingerprint("deadbeef" * 8, ds)
    assert not ok and "不一致" in message


def test_data_fingerprint_detects_tampered_data(workdir: Path) -> None:
    ds = _make_dataset(workdir)
    _, _, fingerprint = verify_data_artifacts(ds)
    (ds / "a.npy").write_bytes(b"tampered")
    ok, message, _ = verify_data_fingerprint(fingerprint, ds)
    assert not ok and "哈希不符" in message


def test_config_hash_ignores_line_endings() -> None:
    """同一内容以 LF 或 CRLF 保存时，配置哈希必须一致（保证归档/跨平台可用）。"""
    from qe.io import sha256_file_normalized

    root = Path(__file__).resolve().parents[1]
    tmp = root / "tmp"
    tmp.mkdir(exist_ok=True)
    lf = tmp / "_hash_lf.yaml"
    crlf = tmp / "_hash_crlf.yaml"
    try:
        lf.write_bytes(b"alpha: 1\nbeta: 2\n")
        crlf.write_bytes(b"alpha: 1\r\nbeta: 2\r\n")
        assert sha256_file_normalized(lf) == sha256_file_normalized(crlf)
    finally:
        lf.unlink(missing_ok=True)
        crlf.unlink(missing_ok=True)


def test_artifact_hash_uses_normalized_text() -> None:
    """文本产物按换行归一化哈希；写入端与校验端必须使用同一函数。"""
    from qe.io import sha256_artifact, sha256_file, sha256_file_normalized

    root = Path(__file__).resolve().parents[1]
    tmp = root / "tmp"
    tmp.mkdir(exist_ok=True)
    target = tmp / "_artifact_lf.json"
    try:
        target.write_bytes(b'{"a": 1}\n')
        assert sha256_artifact(target) == sha256_file_normalized(target)
        assert sha256_artifact(target) != sha256_file(target)
    finally:
        target.unlink(missing_ok=True)
