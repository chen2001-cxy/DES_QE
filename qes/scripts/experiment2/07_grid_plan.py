"""Generate the 96-run formal grid plan without training."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import make_run_id  # noqa: E402
from qe.quantum.identity import grid_candidates  # noqa: E402


def main() -> int:
    cfg_path = ROOT / "configs/experiment2/pqc_v1.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    config_hash = qe_io.sha256_file_normalized(cfg_path)
    cache_hash = cfg["cache_sha256"]
    index_hash = cfg["index"]["sha256"]
    rows = grid_candidates(cfg, config_hash, cache_hash, index_hash)
    seen = set()
    for row in rows:
        seed = row["seed"]
        rid = make_run_id(row["model"], row["candidate_hash"], cache_hash, seed)
        key = (row["model"], row["candidate_hash"], seed)
        if key in seen:
            raise SystemExit(f"duplicate plan row: {key}")
        seen.add(key)
        row["run_id"] = rid
        row["run_dir"] = f"runs/experiment2/{rid}"
    if len(rows) != 96:
        raise SystemExit(f"expected 96 runs, got {len(rows)}")
    summary = Counter(r["model"] for r in rows)
    plan = {"config_sha256": config_hash, "cache_sha256": cache_hash,
            "index_sha256": index_hash, "total_runs": len(rows),
            "per_model": dict(summary), "runs": rows}
    out = ROOT / "reports/experiment2/grid_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"total": len(rows), "per_model": dict(summary)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
