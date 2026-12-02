"""统一路径解析：仓库根、代码根、数据根、结果根，以及旧路径到迁移后位置的映射。

2026-12-02 的目录迁移把可复用实现放到 ``qes/``、原始数据放到 ``data/original/``、
加工数据放到 ``data/processed/``、机器产物放到 ``qes/results_middle/``。冻结配置与
历史脚本里仍写着迁移前的仓库相对路径（``data_processed/``、``reports/``、``runs/``、
``data/`` 等）。为保持 YAML 内容与归一化哈希不变，这里在**解析时**映射，而不是改写
配置或结果文件。

用法：
    from qe.paths import RepoRoot

    ROOT = RepoRoot()                 # 仓库根；ROOT / "旧路径" 自动映射
    ROOT / "data_processed/metr_la_v2"      -> <repo>/data/processed/metr_la_v2
    ROOT / "reports/04_baselines_summary.json" -> <repo>/qes/results_middle/reports/...
    ROOT / "configs/metr_la_v2.yaml"        -> <repo>/qes/configs/metr_la_v2.yaml

绝对路径原样返回；已经是新位置的路径（``data/original/``、``data/processed/``、
``qes/``、``docs/``）不再二次映射。环境变量 ``QES_REPO_ROOT`` 可覆盖仓库根位置。
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "RepoRoot",
    "repo_root",
    "code_root",
    "data_root",
    "original_root",
    "processed_root",
    "results_root",
    "runs_root",
    "reports_root",
    "configs_root",
    "scripts_root",
    "src_root",
    "tests_root",
    "tools_root",
    "docs_root",
    "recurrence_root",
    "delivery_root",
    "legacy_path",
]

# 迁移前的仓库相对前缀 -> 当前相对仓库根的位置。顺序有意义：
# ``data_processed/`` 必须先于 ``data/`` 匹配。
_LEGACY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("data_processed/", "data/processed/"),
    ("reports/", "qes/results_middle/reports/"),
    ("runs/", "qes/results_middle/runs/"),
    ("experiments/", "docs/recurrence/"),
    ("deliverables/", "docs/delivery/"),
    ("docs/experiment1/", "docs/products/experiment1/"),
    ("docs/experiment2/", "docs/products/experiment2/"),
    ("docs/experiment3/", "docs/products/experiment3/"),
    ("docs/exploration/", "docs/products/exploration/"),
    ("docs/guides/", "docs/products/guides/"),
    ("docs/stage1/", "docs/products/stage1/"),
    ("configs/", "qes/configs/"),
    ("scripts/", "qes/scripts/"),
    ("src/", "qes/src/"),
    ("tests/", "qes/tests/"),
    ("tools/", "qes/tools/"),
    ("data/", "data/original/"),
    ("tmp/", "qes/tmp/"),
)

# 已经是迁移后位置的相对前缀，直接使用。
_CURRENT_PREFIXES: tuple[str, ...] = (
    "data/README.md",
    "data/original/",
    "data/processed/",
    "qes/",
)


def repo_root(start: str | os.PathLike[str] | None = None) -> Path:
    """返回仓库根目录。

    优先使用环境变量 ``QES_REPO_ROOT``；否则从给定位置（默认本文件）向上查找同时
    含 ``data/`` 与 ``qes/src/qe/`` 的目录。找不到时回退到本文件的上四级。
    """
    override = os.environ.get("QES_REPO_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    here = Path(start) if start is not None else Path(__file__)
    here = here.expanduser().resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "data").is_dir() and (candidate / "qes" / "src" / "qe").is_dir():
            return candidate
    return Path(__file__).resolve().parents[3]


def code_root() -> Path:
    """代码根：``<repo>/qes``（configs、src、scripts、tests、tools、results_middle 所在处）。"""
    return repo_root() / "qes"


def data_root() -> Path:
    return repo_root() / "data"


def original_root() -> Path:
    return data_root() / "original"


def processed_root() -> Path:
    return data_root() / "processed"


def results_root() -> Path:
    return code_root() / "results_middle"


def runs_root() -> Path:
    return results_root() / "runs"


def reports_root() -> Path:
    return results_root() / "reports"


def configs_root() -> Path:
    return code_root() / "configs"


def scripts_root() -> Path:
    return code_root() / "scripts"


def src_root() -> Path:
    return code_root() / "src"


def tests_root() -> Path:
    return code_root() / "tests"


def tools_root() -> Path:
    return code_root() / "tools"


def docs_root() -> Path:
    return repo_root() / "docs"


def recurrence_root() -> Path:
    return docs_root() / "recurrence"


def delivery_root() -> Path:
    return docs_root() / "delivery"


def to_current(value: str | os.PathLike[str], base: str | os.PathLike[str] | None = None) -> Path:
    """把迁移前的仓库相对路径映射为当前位置；绝对路径原样返回。"""
    path = Path(value)
    if path.is_absolute():
        return path
    text = str(value).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    for prefix in _CURRENT_PREFIXES:
        if text == prefix.rstrip("/") or text.startswith(prefix):
            mapped = text
            break
    else:
        mapped = text
        for prefix, replacement in _LEGACY_PREFIXES:
            if text == prefix.rstrip("/"):
                mapped = replacement.rstrip("/")
                break
            if text.startswith(prefix):
                mapped = replacement + text[len(prefix):]
                break
    return (Path(base) / mapped) if base is not None else Path(mapped)


# 兼容旧调用名；语义与 :func:`to_current` 相同。
legacy_path = to_current


class RepoRoot:
    """仓库根路径对象：``ROOT / "旧仓库相对路径"`` 自动映射到迁移后位置。

    只实现与路径拼接有关的协议（``os.fspath``、``/``），其余属性转发给内部 ``Path``，
    因此 ``str(ROOT)``、``ROOT.glob(...)``、``ROOT.exists()``、``subprocess(cwd=ROOT)``
    等既有用法保持不变。
    """

    __slots__ = ("_base",)

    def __init__(self, base: str | os.PathLike[str] | None = None) -> None:
        self._base = Path(base) if base is not None else repo_root()

    # --- 路径协议 -----------------------------------------------------
    def __fspath__(self) -> str:
        return str(self._base)

    def __str__(self) -> str:
        return str(self._base)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"RepoRoot({self._base.as_posix()!r})"

    def __truediv__(self, key: str | os.PathLike[str]) -> Path:
        if isinstance(key, RepoRoot):
            return self._base / key._base
        if isinstance(key, (str, os.PathLike)):
            return to_current(key, base=self._base)
        return NotImplemented  # type: ignore[return-value]

    def __rtruediv__(self, key: str | os.PathLike[str]) -> Path:
        if isinstance(key, (str, os.PathLike)):
            return to_current(key, base=self._base)
        return NotImplemented  # type: ignore[return-value]

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_base"), name)
