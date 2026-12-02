"""Grid-plan identity and resumable run inspection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_identity(plan: dict) -> dict:
    return {k: plan[k] for k in ("config_sha256", "cache_sha256", "index_sha256")}


def inspect_run(run_dir: Path, row: dict, identity: dict) -> str:
    if not run_dir.exists():
        return "missing"
    meta_path = run_dir / "run_meta.json"
    ckpt = run_dir / "checkpoint.pt"
    val = run_dir / "validation.json"
    if not (meta_path.exists() and ckpt.exists() and val.exists()):
        return "incomplete"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("run_id") != row["run_id"] or meta.get("model") != row["model"]
                or meta.get("candidate_hash") != row["candidate_hash"]
                or meta.get("seed") != row["seed"]):
            return "incomplete"
        for key, value in identity.items():
            if meta.get(key) != value:
                return "incomplete"
        if meta.get("checkpoint_sha256") != file_sha256(ckpt):
            return "incomplete"
    except Exception:
        return "incomplete"
    return "complete"
