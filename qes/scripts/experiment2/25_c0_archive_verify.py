"""C0 归档校验（只读）：核对历史代码 blob、fold 身份与产物哈希。

背景
----
C0 的冻结 OOF 产物在生成时把 ``23_c0_residual.py`` 的字节哈希写进了 fold identity。
2026-12-02 迁移给脚本加了仓库根解析引导，脚本字节变化，因此 ``validate_fold`` 按设计
拒绝用旧 fold 接续新代码（这是正确行为，不修改）。本入口只读地核对**归档本身**：

1. 在 git 历史中找到与 fold 记录一致的历史脚本 blob（默认先试 ``a1994a8``，失败则扫描
   ``scripts/experiment2/23_c0_residual.py`` 的历史提交）；
2. 用历史 blob 的哈希替换当前脚本哈希，重算 fold identity 的其余字段，与归档记录逐项比对；
3. 核对 predictions / model / preprocess / identity / metrics 的 SHA-256 与 oof_manifest 记录。

用法：
    python qes/scripts/experiment2/25_c0_archive_verify.py
    python qes/scripts/experiment2/25_c0_archive_verify.py --code-ref a1994a8
    python qes/scripts/experiment2/25_c0_archive_verify.py --quiet

不写任何文件；不训练、不重建、不修改冻结产物。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import yaml  # noqa: E402

from qe import archive as qe_archive  # noqa: E402
from qe import io as qe_io  # noqa: E402

CODE_PATH = "scripts/experiment2/23_c0_residual.py"  # 迁移前布局；历史 blob 用这个路径
DEFAULT_CODE_REF = "a1994a8"
ARTIFACTS = (
    # metrics 字段, oof_manifest 字段, 文件名
    ("prediction_sha256", "predictions_sha256", "predictions.npz"),
    ("checkpoint_sha256", "checkpoint_sha256", "model.pt"),
    ("preprocess_sha256", "preprocess_sha256", "preprocess.npz"),
    ("identity_sha256", "identity_sha256", "identity.json"),
)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_c0_module():
    spec = importlib.util.spec_from_file_location(
        "c0_residual_archive", ROOT / "scripts/experiment2/23_c0_residual.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def history_commits(limit: int = 400) -> list[str]:
    import subprocess

    result = subprocess.run(
        ["git", "-C", str(ROOT), "log", "--all", "--format=%H", f"--max-count={limit}", "--", CODE_PATH],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def resolve_code_ref(recorded: str, preferred: str | None) -> tuple[str, str]:
    """返回 (ref, blob_sha256)；先试 preferred，再扫描历史提交。"""
    candidates: list[str] = []
    if preferred:
        candidates.append(preferred)
    if DEFAULT_CODE_REF not in candidates:
        candidates.append(DEFAULT_CODE_REF)
    for ref in candidates:
        got = qe_archive.blob_sha256(ROOT, ref, CODE_PATH)
        if got == recorded:
            return ref, got
    for commit in history_commits():
        got = qe_archive.blob_sha256(ROOT, commit, CODE_PATH)
        if got == recorded:
            return commit, got
    raise SystemExit(f"git 历史中找不到与记录一致的历史脚本 blob（记录值 {recorded[:12]}…，路径 {CODE_PATH}）")


def verify(cfg_path: Path, code_ref: str | None, quiet: bool = False) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cache_path = ROOT / cfg["inputs"]["cache"]["path"]
    graph_path = ROOT / cfg["inputs"]["graph"]["path"]
    oof_root = ROOT / cfg["outputs"]["future_run_root"] / "oof"
    manifest = json.loads((oof_root / "oof_manifest.json").read_text(encoding="utf-8"))

    problems: list[str] = []
    checks = 0

    def expect(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            problems.append(message)

    # ---- oof_manifest 顶层身份 ----
    expect(manifest.get("status") == "oof_complete", f"oof_manifest.status={manifest.get('status')!r}")
    expect(manifest.get("cache_sha256") == file_sha(cache_path), "oof_manifest.cache_sha256 与缓存不符")
    expect(manifest.get("graph_sha256") == file_sha(graph_path), "oof_manifest.graph_sha256 与图文件不符")
    expect(
        manifest.get("config_normalized_sha256") == qe_io.sha256_file_normalized(cfg_path),
        "oof_manifest.config_normalized_sha256 与配置不符",
    )

    seeds = [int(s) for s in manifest.get("seeds", [])]
    folds_cfg = {fold["id"]: fold for fold in cfg["folds"]}
    folds = list(manifest.get("folds", []))
    expect(len(seeds) * len(folds) == len(manifest.get("runs", {})), "oof_manifest runs 数量与 seeds×folds 不符")

    # ---- 取 fold 记录的历史代码哈希 ----
    recorded_codes: set[str] = set()
    for seed in seeds:
        for fold_id in folds:
            metrics = json.loads((oof_root / f"seed{seed}" / fold_id / "metrics.json").read_text(encoding="utf-8"))
            recorded_codes.add(str(metrics["identity"]["code_sha256"]))
    expect(len(recorded_codes) == 1, f"9 个 fold 的 code_sha256 不一致：{sorted(recorded_codes)}")
    recorded_code = sorted(recorded_codes)[0]
    ref, blob_sha = resolve_code_ref(recorded_code, code_ref)

    module = load_c0_module()
    cache = module.load_cache(cache_path)

    # ---- 逐 fold ----
    for seed in seeds:
        for fold_id in folds:
            run = f"seed{seed}/{fold_id}"
            directory = oof_root / f"seed{seed}" / fold_id
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            identity = json.loads((directory / "identity.json").read_text(encoding="utf-8"))
            entry = manifest["runs"].get(run, {})

            expect(metrics.get("completed") is True, f"{run}: metrics.completed 不为 true")
            expect(identity == metrics.get("identity"), f"{run}: identity.json 与 metrics.identity 不同")
            expect(entry.get("metrics_sha256") == file_sha(directory / "metrics.json"), f"{run}: metrics 哈希不符")
            for metrics_key, manifest_key, name in ARTIFACTS:
                expect(entry.get(manifest_key) == file_sha(directory / name), f"{run}: oof_manifest.{manifest_key} 与 {name} 不符")
                expect(metrics.get(metrics_key) == file_sha(directory / name), f"{run}: metrics.{metrics_key} 与 {name} 不符")

            data = module.prepare_fold(cache, cfg, folds_cfg[fold_id], seed)
            expected = module.build_identity(cfg_path, cfg, cache_path, data, seed, folds_cfg[fold_id], int(metrics["epochs"]))
            expected["code_sha256"] = blob_sha
            for key in sorted(set(expected) | set(identity)):
                expect(expected.get(key) == identity.get(key), f"{run}: identity.{key} 不符（期望 {expected.get(key)!r}）")

    return {
        "checks": checks,
        "problems": problems,
        "code_ref": ref,
        "code_sha256": blob_sha,
        "folds": len(seeds) * len(folds),
        "cache_sha256": manifest.get("cache_sha256"),
        "quiet": quiet,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="C0 冻结 OOF 归档校验（只读）")
    parser.add_argument("--config", default="configs/experiment2/c0_residual.yaml")
    parser.add_argument("--code-ref", default=None, help="历史脚本所在提交/标签；默认先试 a1994a8，再扫描历史")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    cfg_path = ROOT / args.config
    report = verify(cfg_path, args.code_ref, quiet=args.quiet)
    if not report["quiet"]:
        print("C0 归档校验（只读）")
        print(f"  配置        {args.config}")
        print(f"  代码引用    {report['code_ref']}（{report['code_sha256'][:12]}…）")
        print(f"  fold 数     {report['folds']}")
        print(f"  检查项      {report['checks']}")
    for item in report["problems"]:
        print(f"  - {item}")
    if report["problems"]:
        print(f"C0 归档校验失败（{len(report['problems'])} 项）")
        return 1
    print("C0 归档校验通过：历史代码 blob、fold 身份与产物哈希一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
