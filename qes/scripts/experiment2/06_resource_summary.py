"""Summarize per-model resource calibration JSONs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()
base = ROOT / "runs/experiment2/resource_check"
rows = []
for path in sorted(base.glob("*/resource_check.json")):
    rows.append(json.loads(path.read_text(encoding="utf-8")))
summary = {
    "models": {r["model"]: r for r in rows},
    "estimated_total_seconds": sum(r.get("estimated_model_seconds", 0.0) for r in rows),
    "estimated_total_hours": sum(r.get("estimated_model_hours", 0.0) for r in rows),
    "candidate_runs": sum(r.get("model_runs", 0) for r in rows),
}
(base / "resource_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
