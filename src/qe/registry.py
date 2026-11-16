"""实验产物的身份与溯源。

三件事：
1. 校验"冻结参数记录的配置哈希"是否等于"当前实验配置的哈希"，不一致就拒绝运行；
2. 生成汇总文件后缀（完整四档 vs 部分预算）；
3. 生成独立的运行目录名，避免部分运行覆盖主线轨迹。

放进 `qe` 包里，脚本与测试都能直接引用，不必 import scripts。

阅读提示
--------
- 哈希链：配置哈希（实验 YAML）→ 参数哈希（params.json）→ run_id；
  数据指纹由产物清单逐文件 sha256 再哈希得到，保证"同输入同身份"。
- `verify_*` 函数在脚本开头调用，不一致时应在读数据/写结果之前退出。
- run_id 格式：{full|partial_bXX}_{data8}_{config8}_{params8}，时间戳不进入身份。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .io import sha256_artifact, sha256_file, sha256_file_normalized


def verify_config_hash(recorded: str | None, config_path: Path) -> tuple[bool, str]:
    """返回 (是否一致, 说明)。不一致时调用方应拒绝运行并提示重跑 03。"""
    current = sha256_file_normalized(config_path)
    if not recorded:
        return False, "冻结参数没有记录配置哈希（config_sha256 缺失），无法确认身份；请重跑 scripts/03。"
    if recorded != current:
        return False, (
            "冻结参数记录的配置哈希与当前实验配置不一致：\n"
            f"  params.json: {recorded}\n"
            f"  当前配置:    {current}\n"
            "配置已经变化，旧参数不再适用；请先重跑 scripts/03_fit_reconstructor.py。"
        )
    return True, f"配置哈希一致：{current[:12]}…"


def params_are_trial(params: dict) -> bool:
    """冻结参数是否来自试跑（网格不完整）。

    兼容旧参数：缺少 `protocol` 字段时按“非试跑”处理；
    有 `protocol` 时，`trial=True` 或 `grid_complete=False` 都视为试跑。
    """
    protocol = params.get("protocol") or {}
    if not isinstance(protocol, dict):
        return True
    return bool(protocol.get("trial", False)) or not bool(protocol.get("grid_complete", True))


def summary_tag(budgets, configured_budgets) -> str:
    """完整四档返回空串；部分预算返回 `_partial_b20_b30` 形式的后缀。"""
    chosen = sorted({round(float(b), 4) for b in budgets})
    configured = sorted({round(float(b), 4) for b in configured_budgets})
    if chosen == configured:
        return ""
    return "_partial_" + "_".join(f"b{int(round(b * 100)):02d}" for b in chosen)


def greedy_options(sel_cfg: dict) -> dict:
    """把配置里的贪心选项映射成 `select_greedy_online` 的关键字参数。

    单独抽出来是为了让"配置 → 正式调用"的接线可以被测试，
    避免配置改了但脚本漏传、静默使用默认值。
    """
    return {
        "mode": str(sel_cfg.get("greedy_weighting", "staleness")),
        "rho": float(sel_cfg.get("activity_rho", 0.9)),
    }


def verify_data_artifacts(processed_dir: Path) -> tuple[bool, str, str]:
    """逐文件校验数据产物：清单非空、文件存在、实际 SHA256 与清单一致。

    返回 (是否通过, 说明, 数据指纹)。只有全部通过才给出指纹；
    指纹仍由清单内容生成，保证相同数据得到相同身份。
    """
    meta_path = processed_dir / "dataset_meta.json"
    if not meta_path.is_file():
        return False, f"缺少 {meta_path}", ""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    artifacts = meta.get("artifacts") or []
    if not artifacts:
        return False, "产物清单为空，无法确认数据身份", ""

    problems = []
    for item in artifacts:
        path = processed_dir / item["path"]
        if not path.is_file():
            problems.append(f"缺失 {item['path']}")
        elif sha256_artifact(path) != item["sha256"]:
            problems.append(f"哈希不符 {item['path']}")
    if problems:
        return False, "；".join(problems[:5]), ""

    payload = "\n".join(f"{p}:{h}" for p, h in sorted((a["path"], a["sha256"]) for a in artifacts))
    return True, f"{len(artifacts)} 个数据产物校验通过", hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_data_fingerprint(recorded: str | None, processed_dir: Path) -> tuple[bool, str, str]:
    """数据指纹一致性：先逐文件校验，再比对 params 记录的数据指纹。

    返回 (是否通过, 说明, 当前指纹)。缺失或不一致都要拒绝运行，因为
    "参数是针对哪批数据拟合的"无法再从其他字段推断。
    """
    ok, message, current = verify_data_artifacts(processed_dir)
    if not ok:
        return False, message, ""
    if not recorded:
        return False, "params.json 没有记录 data_fingerprint，无法确认参数对应的数据；请重跑 scripts/03。", current
    if recorded != current:
        return False, (
            "数据指纹与参数记录不一致：\n"
            f"  params.json: {recorded}\n"
            f"  当前数据:    {current}\n"
            "数据已被重新生成，旧参数不再适用；请重跑 scripts/03_fit_reconstructor.py。"
        ), current
    return True, f"数据指纹一致：{current[:12]}…", current


def data_fingerprint(processed_dir: Path) -> str:
    """数据产物指纹：对 dataset_meta 里全部产物的 (名字, sha256) 排序后再哈希。

    直接用产物清单，而不是预处理配置哈希——否则"配置没变但数据文件被换掉"会漏检。
    """
    meta = json.loads((processed_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    items = sorted((a["path"], a["sha256"]) for a in meta.get("artifacts", []))
    payload = "\n".join(f"{name}:{digest}" for name, digest in items)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_run_id(data_hash: str, config_hash: str, params_hash: str, tag: str) -> str:
    """运行目录名：{full|partial_bXX}_{data8}_{config8}_{params8}。

    时间戳不作为身份的一部分，保证相同输入得到相同目录名。
    """
    base = tag.lstrip("_") or "full"
    return f"{base}_{data_hash[:8]}_{config_hash[:8]}_{params_hash[:8]}"
