"""C0 归档校验入口的回归测试（只读，依赖本地 git 历史）。

validate_fold 对“旧 fold × 新代码”按设计拒绝；归档本身由
``scripts/experiment2/25_c0_archive_verify.py`` 核对历史代码 blob、fold 身份与产物哈希。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

pytestmark = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="没有 .git 历史，归档校验无法运行")


def _module():
    path = ROOT / "scripts/experiment2/25_c0_archive_verify.py"
    spec = importlib.util.spec_from_file_location("c0_archive_verify", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _recorded_code_hash() -> str:
    path = ROOT / "runs/experiment2/c0/oof/seed0/fold1/metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))["identity"]["code_sha256"]


def test_c0_archive_verifier_passes():
    mod = _module()
    report = mod.verify(ROOT / "configs/experiment2/c0_residual.yaml", None)
    assert report["problems"] == []
    assert report["folds"] == 9
    assert report["checks"] >= 200
    assert report["code_sha256"] == _recorded_code_hash()
    # 历史引用必须是一个真实提交，而不是工作区文件
    assert mod.qe_archive.commit_sha(ROOT, report["code_ref"]) is not None


def test_current_c0_script_differs_from_archived_blob():
    """迁移给脚本加了仓库根引导；validate_fold 的拒绝正是建立在这个差异上。"""
    current = hashlib.sha256((ROOT / "scripts/experiment2/23_c0_residual.py").read_bytes()).hexdigest()
    assert current != _recorded_code_hash()
