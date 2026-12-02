"""Explicitly archive an incomplete run; never called automatically."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    src = ROOT / "runs/experiment2" / args.run_id
    if not src.exists():
        raise SystemExit(f"run does not exist: {src}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = ROOT / "runs/experiment2/incomplete" / f"{args.run_id}_{stamp}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"moved {src} -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
