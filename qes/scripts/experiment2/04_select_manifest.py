"""Build the validation-only selection manifest for PQC V1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.selection import select_manifest, write_manifest  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment2/pqc_v1.yaml")
    parser.add_argument("--runs-dir", default="runs/experiment2")
    parser.add_argument("--out", default="reports/experiment2/selection_manifest.json")
    args = parser.parse_args(argv)
    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    plan_path = ROOT / "reports/experiment2/grid_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cfg_hash = qe_io.sha256_file_normalized(cfg_path)
    if (plan["config_sha256"] != cfg_hash or plan["cache_sha256"] != cfg["cache_sha256"]
            or plan["index_sha256"] != cfg["index"]["sha256"]):
        raise SystemExit("grid plan identity mismatch")
    expected = {r["run_id"] for r in plan["runs"]}
    non_run = {"resource_check", "runtime_preflight", "server_preflight", "incomplete", "logs"}
    actual = {p.name for p in (ROOT / args.runs_dir).iterdir()
              if p.is_dir() and p.name not in non_run}
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise SystemExit(f"grid plan mismatch: missing={missing[:5]} extra={extra[:5]}")
    records = []
    for path in sorted((ROOT / args.runs_dir).iterdir()):
        if not path.is_dir() or path.name == "resource_check":
            continue
        meta_path = path / "run_meta.json"
        val_path = path / "validation.json"
        if not meta_path.exists() or not val_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        val = json.loads(val_path.read_text(encoding="utf-8"))
        if (meta.get("config_sha256") != qe_io.sha256_file_normalized(cfg_path)
                or meta.get("cache_sha256") != cfg["cache_sha256"]
                or meta.get("index_sha256") != cfg["index"]["sha256"]):
            raise SystemExit(f"run identity mismatch: {path}")
        checkpoint = path / "checkpoint.pt"
        if not checkpoint.exists() or qe_io.sha256_file(checkpoint) != meta["checkpoint_sha256"]:
            raise SystemExit(f"checkpoint mismatch: {path}")
        meta["validation"] = val
        records.append(meta)
    manifest = select_manifest(records)
    manifest["identity"] = {
        "config_sha256": cfg_hash,
        "cache_sha256": cfg["cache_sha256"],
        "index_sha256": cfg["index"]["sha256"],
        "selection_source": "validation only; all M1-M6 required",
    }
    write_manifest(ROOT / args.out, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
