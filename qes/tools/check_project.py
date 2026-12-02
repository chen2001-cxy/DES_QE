"""项目结构自检（2026-12-02 迁移后的 qes 布局）。

检查项：仓库根与代码根的必备文件/目录、docs 分层、Markdown 链接、脚本登记、
交付清单、实验身份清单、禁止提交路径。

两类核对分开：
- **现行文档链接**：始终检查工作区里的 Markdown 链接与索引登记；
- **归档身份**：``--verify-hashes`` 按清单记录的生成时内容核对。现行文件与记录不同时，
  到清单声明的引用（``frozen_ref`` / ``frozen_tag``）与仓库 tag 中查历史 blob；
  历史版本一致则只报告“现行已变更”，不覆盖清单记录。

用法：
    python qes/tools/check_project.py                  # 检查并打印问题
    python qes/tools/check_project.py --quiet          # 只打印问题
    python qes/tools/check_project.py --verify-hashes  # 核对归档身份（较慢）
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # 仓库根：<repo>/qes/tools/check_project.py
sys.path.insert(0, str(ROOT / "qes" / "src"))

from qe import archive as qe_archive  # noqa: E402
from qe import paths as qe_paths  # noqa: E402

REPO = qe_paths.repo_root()
CODE = qe_paths.code_root()
DOCS = REPO / "docs"
RESOLVER = qe_paths.RepoRoot(REPO)

ROOT_FILES = {
    "README.md", "AGENTS.md", "requirements.txt", "requirements-ds.txt",
    "requirements-quantum.txt", "pytest.ini", ".gitignore", ".gitattributes",
}
REQUIRED_DIRS = [
    "data/original",
    "data/processed",
    "docs/products",
    "docs/recurrence",
    "docs/delivery",
    "qes/configs",
    "qes/results_middle",
    "qes/scripts",
    "qes/src",
    "qes/tests",
    "qes/tools",
]
DOCS_ROOT = {
    "00-索引.md", "01-数据核验报告.md", "02-预处理与交接说明.md",
    "03-分叉决策登记表.md", "09-状态台账.md", "STRUCTURE.md", "README.md",
}
# 文档入口：严格检查链接；其余 docs 文档同样检查，历史记录如仍引用旧路径需登记说明。
ENTRY_DOCS = [
    REPO / "README.md",
    REPO / "AGENTS.md",
    CODE / "README.md",
    REPO / "data" / "README.md",
    DOCS / "README.md",
    DOCS / "STRUCTURE.md",
    DOCS / "00-索引.md",
    CODE / "scripts" / "README.md",
    CODE / "configs" / "README.md",
    CODE / "results_middle" / "README.md",
]
FORBIDDEN_TRACKED = [
    re.compile(r"^data/original/"),
    re.compile(r"^data_processed/"),
    re.compile(r"^data/processed/metr_la/"),
    re.compile(r"^data/processed/metr_la_v2/runs/baselines/[^/]+\.(npz|json)$"),
    re.compile(r"^try/"),
    re.compile(r"^scratch/"),
    re.compile(r"(^|/)__pycache__/"),
    re.compile(r"(^|/)\.pytest_cache/"),
    re.compile(r"^tmp/"),
    re.compile(r"^qes/tmp/"),
    re.compile(r"\.pyc$"),
    re.compile(r"^\.idea/"),
    re.compile(r"^docs/_local/"),
    re.compile(r"^qes/results_middle/reports/.*_smoke_"),
]


def git_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True)
    if out.returncode != 0:
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def rel(path: Path) -> str:
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def check_root(problems: list[str]) -> None:
    for name in ROOT_FILES:
        if not (REPO / name).exists():
            problems.append(f"缺少根文件：{name}")
    for item in REPO.iterdir():
        if item.name.startswith(".") or item.name in ROOT_FILES:
            continue
        if item.is_file():
            problems.append(f"根目录出现散落文件：{item.name}")
    for name in REQUIRED_DIRS:
        if not (REPO / name).exists():
            problems.append(f"缺少目录：{name}")


def check_docs(problems: list[str]) -> None:
    actual_root = {p.name for p in DOCS.glob("*.md")}
    for name in sorted(DOCS_ROOT - actual_root):
        problems.append(f"docs 根缺少：{name}")
    for name in sorted(actual_root - DOCS_ROOT):
        problems.append(f"docs 根多出未登记文件：{name}")
    for group in ("products", "recurrence", "delivery"):
        if not (DOCS / group).exists():
            problems.append(f"缺少文档分组：docs/{group}")


def check_scripts(problems: list[str]) -> None:
    readme = CODE / "scripts" / "README.md"
    if not readme.exists():
        problems.append("缺少 qes/scripts/README.md")
        return
    text = readme.read_text(encoding="utf-8")
    for script in sorted((CODE / "scripts").rglob("*.py")):
        if script.name == "__init__.py":
            continue
        if script.name not in text:
            problems.append(f"qes/scripts/README.md 未登记：{script.name}")


def check_links(problems: list[str]) -> None:
    pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    files = list(ENTRY_DOCS)
    files += sorted(DOCS.rglob("*.md"))
    files += sorted((REPO / "data").rglob("*.md"))
    seen: set[Path] = set()
    for md in files:
        if not md.exists() or md in seen:
            continue
        seen.add(md)
        text = md.read_text(encoding="utf-8")
        for target in pattern.findall(text):
            target = target.strip()
            if target.startswith(("http://", "https://", "#", "mailto:", "sandbox:")):
                continue
            path = target.split("#")[0].strip()
            if not path:
                continue
            if not (md.parent / path).exists():
                problems.append(f"断链：{rel(md)} -> {target}")


def check_index(problems: list[str]) -> None:
    index = DOCS / "00-索引.md"
    if not index.exists():
        return
    text = index.read_text(encoding="utf-8")
    for md in sorted(DOCS.rglob("*.md")):
        if md.name == "00-索引.md":
            continue
        if md.name not in text:
            problems.append(f"docs/00-索引.md 未登记：{rel(md)}")


def check_delivery(problems: list[str]) -> None:
    for manifest in sorted((DOCS / "delivery").glob("*/MANIFEST.md")):
        text = manifest.read_text(encoding="utf-8")
        stage = manifest.parent
        for item in sorted(stage.iterdir()):
            if item.name == "MANIFEST.md" or item.is_dir():
                continue
            if item.name not in text:
                problems.append(f"{rel(manifest)} 未登记：{item.name}")


def _walk_identity(node, out: list[tuple[str, str | None]]) -> None:
    if isinstance(node, dict):
        path = node.get("path")
        if isinstance(path, str):
            sha = node.get("sha256")
            out.append((path, sha if isinstance(sha, str) else None))
        for value in node.values():
            _walk_identity(value, out)
    elif isinstance(node, list):
        for value in node:
            _walk_identity(value, out)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_refs(data) -> list[str]:
    """清单声明的历史引用；按优先级排列，并补上仓库 tag 作为兜底。"""
    refs: list[str] = []
    if isinstance(data, dict):
        for key in ("frozen_ref", "frozen_tag", "archive_ref", "ref"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                refs.append(value.strip())
    for tag in qe_archive.tags(REPO):
        if tag not in refs:
            refs.append(tag)
    return refs


def _archive_match(path: str, expected: str, refs: list[str]) -> str | None:
    """在给定历史引用中查找与清单记录一致的 blob；返回命中的引用。"""
    for ref in refs:
        actual = qe_archive.blob_sha256(REPO, ref, path)
        if actual is not None and actual.lower() == expected.lower():
            return ref
    return None


def check_recurrence(problems: list[str], verify_hashes: bool=False) -> None:
    try:
        import yaml
    except ModuleNotFoundError:  # pragma: no cover - 环境缺 PyYAML 时跳过
        problems.append("缺少 PyYAML，无法核对实验身份清单")
        return
    for manifest in sorted((DOCS / "recurrence").glob("*/MANIFEST.yaml")):
        try:
            data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:  # pragma: no cover - 清单损坏
            problems.append(f"{rel(manifest)} 无法解析：{exc}")
            continue
        entries: list[tuple[str, str | None]] = []
        _walk_identity(data, entries)
        refs = _archive_refs(data) if verify_hashes else []
        missing = 0
        drift: list[tuple[str, str]] = []
        for path, sha in entries:
            target = RESOLVER / path
            if not target.exists():
                missing += 1
                problems.append(f"{rel(manifest)} 路径不存在：{path} -> {rel(target)}")
                continue
            if not (verify_hashes and sha):
                continue
            actual = _sha256(target)
            if actual.lower() == sha.lower():
                continue
            # 现行文件变了：回到清单声明的历史版本核对，不用现行内容覆盖记录。
            matched = _archive_match(path, sha, refs)
            if matched is not None:
                drift.append((path, matched))
            else:
                problems.append(
                    f"{rel(manifest)} 哈希不符：{path}（清单 {sha[:8]}…，现行 {actual[:8]}…，历史引用中未找到一致版本）"
                )
        problem_definition = data.get("problem_definition") if isinstance(data, dict) else None
        if isinstance(problem_definition, str):
            if not (manifest.parent / problem_definition).exists():
                problems.append(f"{rel(manifest)} problem_definition 断链：{problem_definition}")
        if missing:
            print(f"提示：{rel(manifest)} 共 {len(entries)} 条身份路径，{missing} 条未解析到文件")
        if drift:
            print(f"归档核对：{rel(manifest)} 有 {len(drift)} 条现行文件与清单记录不同，历史版本一致（按归档记录保留）：")
            for path, ref in drift:
                print(f"  - {path}（历史引用 {ref}）")


def check_tracked(problems: list[str]) -> None:
    # git 索引仍可能记录迁移前的旧路径；先映射到当前位置再判断，
    # 这样"待提交的目录迁移"不会被误报为新增违规文件。
    for name in git_files():
        mapped = qe_paths.to_current(name).as_posix()
        for pattern in FORBIDDEN_TRACKED:
            if pattern.search(mapped):
                problems.append(f"不应提交的文件：{name}")
                break


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--verify-hashes", action="store_true", help="按清单记录核对归档身份（较慢）")
    args = parser.parse_args(argv)
    problems: list[str] = []
    check_root(problems)
    check_docs(problems)
    check_scripts(problems)
    check_links(problems)
    check_index(problems)
    check_delivery(problems)
    check_recurrence(problems, verify_hashes=args.verify_hashes)
    check_tracked(problems)
    if problems:
        print(f"结构自检失败（{len(problems)} 项）：")
        for item in problems:
            print(f"  - {item}")
        return 1
    if not args.quiet:
        print("结构自检通过：根目录、docs 分层、链接、脚本登记、交付清单、身份路径、禁止文件。")
        if args.verify_hashes:
            print("归档身份核对通过：清单记录与现行文件或历史引用一致（独立看现行文档链接另行检查）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
