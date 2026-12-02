"""只读 Git 归档查询：按历史引用读取 blob，用于核对生成时的身份。

用途：
    from qe.archive import blob_sha256, commit_sha, tags

    blob_sha256(REPO, "experiment1-integrated-2026-11-23", "docs/experiment1/00-实验一索引.md")

注意：路径必须写成**该引用所在版本的仓库相对路径**（迁移前布局），不能用
``qe.paths`` 映射后的新路径；本模块不做路径映射，也不写任何文件。
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

__all__ = ["commit_sha", "blob_bytes", "blob_sha256", "exists_at", "tags"]


def _run(repo: str | Path, *args: str, text: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=text,
        encoding="utf-8" if text else None,
        errors="replace" if text else None,
    )


def commit_sha(repo: str | Path, ref: str) -> str | None:
    """把 ref 解析成提交哈希；ref 不存在或 git 不可用时返回 None。"""
    result = _run(repo, "rev-parse", "--verify", f"{ref}^{{commit}}", text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def blob_bytes(repo: str | Path, ref: str, path: str) -> bytes | None:
    """读取 ``ref:path`` 的原始字节；路径不存在时返回 None。"""
    result = _run(repo, "cat-file", "blob", f"{ref}:{path}")
    if result.returncode != 0:
        return None
    return result.stdout


def blob_sha256(repo: str | Path, ref: str, path: str) -> str | None:
    data = blob_bytes(repo, ref, path)
    return None if data is None else hashlib.sha256(data).hexdigest()


def exists_at(repo: str | Path, ref: str, path: str) -> bool:
    result = _run(repo, "cat-file", "-e", f"{ref}:{path}")
    return result.returncode == 0


def tags(repo: str | Path) -> list[str]:
    result = _run(repo, "tag", "--list", text=True)
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]
