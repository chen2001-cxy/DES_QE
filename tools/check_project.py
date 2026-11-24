"""项目结构自检：根目录、文档分组、链接、脚本登记、禁止提交文件。

用法：
    python tools/check_project.py           # 检查并打印问题，非零退出表示失败
    python tools/check_project.py --quiet   # 只打印问题
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {
    "README.md", "AGENTS.md", "requirements.txt", "requirements-ds.txt",
    "requirements-quantum.txt", "pytest.ini", ".gitignore", ".gitattributes",
}
REQUIRED_DIRS = ["configs", "docs", "reports", "scripts", "src", "tests", "tools", "deliverables/stage1"]
DOCS_ROOT = {"00-索引.md", "01-数据核验报告.md", "02-预处理与交接说明.md", "03-分叉决策登记表.md", "09-状态台账.md", "STRUCTURE.md"}
DOCS_GUIDES = {"20-项目导读.md", "21-代码阅读路线.md", "22-环境统一与复现核验.md"}
DOCS_STAGE1 = {"29-第一阶段整体实验报告.md"}
FORBIDDEN_TRACKED = [
    re.compile(r"^data/.*\.(h5|pkl|csv|txt)$"),
    re.compile(r"^data_processed/metr_la/"),
    re.compile(r"^scratch/"),
    re.compile(r"(^|/)__pycache__/"),
    re.compile(r"(^|/)\.pytest_cache/"),
    re.compile(r"^tmp/"),
    re.compile(r"\.pyc$"),
    re.compile(r"^\.idea/"),
]


def git_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def check_root(problems: list[str]) -> None:
    for name in ROOT_FILES:
        if not (ROOT / name).exists():
            problems.append(f"缺少根文件：{name}")
    for item in ROOT.iterdir():
        if item.name.startswith(".") or item.name in ROOT_FILES:
            continue
        if item.is_file():
            problems.append(f"根目录出现散落文件：{item.name}")
    for name in REQUIRED_DIRS:
        if not (ROOT / name).exists():
            problems.append(f"缺少目录：{name}")


def check_docs(problems: list[str]) -> None:
    docs = ROOT / "docs"
    actual_root = {p.name for p in docs.glob("*.md")}
    actual_guides = {p.name for p in (docs / "guides").glob("*.md")} if (docs / "guides").exists() else set()
    actual_stage1 = {p.name for p in (docs / "stage1").glob("*.md")} if (docs / "stage1").exists() else set()
    for label, expected, actual in (
        ("docs 根", DOCS_ROOT, actual_root),
        ("docs/guides", DOCS_GUIDES, actual_guides),
        ("docs/stage1", DOCS_STAGE1, actual_stage1),
    ):
        missing = expected - actual
        extra = actual - expected
        for name in sorted(missing):
            problems.append(f"{label} 缺少：{name}")
        for name in sorted(extra):
            problems.append(f"{label} 多出未登记文件：{name}")


def check_scripts(problems: list[str]) -> None:
    readme = ROOT / "scripts/README.md"
    if not readme.exists():
        problems.append("缺少 scripts/README.md")
        return
    text = readme.read_text(encoding="utf-8")
    for script in sorted((ROOT / "scripts").rglob("*.py")):
        if script.name not in text:
            problems.append(f"scripts/README.md 未登记：{script.name}")


def check_links(problems: list[str]) -> None:
    pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    files = [ROOT / "README.md", ROOT / "AGENTS.md"]
    files += sorted((ROOT / "docs").rglob("*.md"))
    for md in files:
        if not md.exists():
            continue
        text = md.read_text(encoding="utf-8")
        for target in pattern.findall(text):
            target = target.strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            path = target.split("#")[0]
            if not path:
                continue
            if not (md.parent / path).exists():
                problems.append(f"断链：{md.relative_to(ROOT)} -> {target}")


def check_index(problems: list[str]) -> None:
    index = ROOT / "docs/00-索引.md"
    if not index.exists():
        return
    text = index.read_text(encoding="utf-8")
    for md in sorted((ROOT / "docs").rglob("*.md")):
        if md.name == "00-索引.md":
            continue
        if md.name not in text:
            problems.append(f"docs/00-索引.md 未登记：{md.name}")


def check_manifest(problems: list[str]) -> None:
    stage = ROOT / "deliverables/stage1"
    manifest = stage / "MANIFEST.md"
    if not manifest.exists():
        problems.append("缺少 deliverables/stage1/MANIFEST.md")
        return
    text = manifest.read_text(encoding="utf-8")
    for item in sorted(stage.glob("*")):
        if item.name == "MANIFEST.md":
            continue
        if item.name not in text:
            problems.append(f"MANIFEST 未登记：{item.name}")



def check_exp2_manifest(problems: list[str]) -> None:
    manifest = ROOT / "experiments/exp2_quantum_sensor_selection/MANIFEST.yaml"
    if not manifest.exists():
        return
    text = manifest.read_text(encoding="utf-8")
    m = re.search(r"^problem_definition:\s*(.+)$", text, re.M)
    if not m:
        problems.append("实验二 MANIFEST 缺少 problem_definition")
        return
    target = (manifest.parent / m.group(1).strip()).resolve()
    outer = ROOT.parent.parent / "11.16-11.30"
    if not outer.exists():
        print("提示：外层 11.16-11.30 未提供，跳过实验二问题定义检查")
        return
    if not target.exists():
        problems.append(f"实验二 MANIFEST 问题定义断链：{target}")


def check_tracked(problems: list[str]) -> None:
    for name in git_files():
        for pattern in FORBIDDEN_TRACKED:
            if pattern.search(name.replace("\\", "/")):
                problems.append(f"不应提交的文件：{name}")
                break


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    problems: list[str] = []
    check_root(problems)
    check_docs(problems)
    check_scripts(problems)
    check_links(problems)
    check_index(problems)
    check_manifest(problems)
    check_exp2_manifest(problems)
    check_tracked(problems)
    if problems:
        print(f"结构自检失败（{len(problems)} 项）：")
        for item in problems:
            print(f"  - {item}")
        return 1
    if not args.quiet:
        print("结构自检通过：根目录、docs 分组、链接、脚本登记、MANIFEST、禁止文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
