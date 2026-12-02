"""Measure selected-model inference cost and circuit structure; no training/evaluation."""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

import pennylane as qml  # noqa: E402
from qe import io as qe_io  # noqa: E402
from qe.quantum.experiment import load_experiment_data  # noqa: E402
from qe.quantum.pqc import PQCConfig, PQCSetModel  # noqa: E402
from qe.quantum.train import build_model, predict_ridge, predict_scores  # noqa: E402


def load_model(model, entry, data):
    run = next(iter(entry["runs"].values()))
    rdir = ROOT / "runs/experiment2" / run["run_id"]
    h = entry["hyperparameters"]
    if model == "M5":
        payload = torch.load(rdir / "checkpoint.pt", weights_only=False)
        return payload["model"], int(payload["model"]["w"].size)
    obj = build_model(model, hidden=int(h["hidden"]), init_scale=float(h["init_scale"]))
    obj.load_state_dict(torch.load(rdir / "checkpoint.pt", weights_only=True))
    obj.eval()
    return obj, int(sum(p.numel() for p in obj.parameters()))


def infer(model, obj, data, ctx_idx):
    if model == "M5":
        return predict_ridge(obj, data, ctx_idx)
    return predict_scores(model, obj, data, ctx_idx, np.arange(176))


def circuit_stats(model_id, obj):
    if model_id not in ("M1", "M2"):
        return None
    angles = torch.zeros(1, 6, dtype=torch.float64)
    tape = qml.workflow.construct_tape(obj._qnode)(angles, obj.weights)
    wire_depth = {}
    for op in tape.operations:
        wires = list(op.wires)
        d = max((wire_depth.get(int(w), 0) for w in wires), default=0) + 1
        for w in wires:
            wire_depth[int(w)] = d
    return {
        "qubits": 6,
        "depth": int(max(wire_depth.values(), default=0)),
        "operations": int(len(tape.operations)),
        "cnot_count": int(sum(op.name == "CNOT" for op in tape.operations)),
        "measurements": int(len(tape.measurements)),
        "analytic_expectation": True,
        "shots": "analytic statevector; no finite shots",
        "qnode_calls_per_context": 2,
        "circuit_executions_per_context": 177,
    }


def training_times():
    from collections import defaultdict
    by_model = defaultdict(lambda: [0, 0.0])
    for p in (ROOT / "runs/experiment2").glob("*/run_meta.json"):
        if p.parent.name.startswith(("M1_", "M2_", "M3_", "M4_", "M5_", "M6_")):
            d = json.loads(p.read_text(encoding="utf-8"))
            by_model[d["model"]][0] += 1
            by_model[d["model"]][1] += float(d.get("elapsed_seconds", 0.0))
    return {m: {"runs": v[0], "run_meta_seconds": v[1]} for m, v in by_model.items()}


def execution_times():
    rows = []
    for line in (ROOT / "reports/experiment2/grid_execution.log").read_text(encoding="utf-8").splitlines():
        m = re.search(r"run=([^ ]+) rc=([^ ]+) elapsed=([0-9.]+)s state=([^ ]+)", line)
        if m:
            rows.append((m.group(1), float(m.group(3))))
    total = sum(v for _, v in rows)
    if not rows:
        return {"commands": 0, "command_seconds": 0.0, "wall_seconds": None}
    from datetime import datetime as dt
    stamps = []
    for line in (ROOT / "reports/experiment2/grid_execution.log").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(\S+) run=([^ ]+) rc=([^ ]+) elapsed=([0-9.]+)s", line)
        if m:
            stamps.append((dt.fromisoformat(m.group(1)), float(m.group(4))))
    first = min(stamps, key=lambda x: x[0])
    start = first[0] - timedelta(seconds=first[1])
    end = max(t for t, _ in stamps)
    return {"commands": len(rows), "command_seconds": total,
            "wall_seconds": (end - start).total_seconds()}


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs/experiment2/pqc_v1.yaml").read_text(encoding="utf-8"))
    manifest_path = ROOT / "reports/experiment2/selection_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache = ROOT / cfg["cache"]
    data = load_experiment_data(cache, cfg["holdout"]["seed"], cfg["holdout"]["fraction"])
    ctx = np.array([int(np.flatnonzero(data.split.eval)[0])])
    torch.set_num_threads(1)
    torch.manual_seed(0)

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cache_sha256": qe_io.sha256_file(cache),
        "index_sha256": qe_io.sha256_file(ROOT / cfg["index"]["path"]),
        "manifest_sha256": qe_io.sha256_file(manifest_path),
        "context": int(ctx[0]),
        "contexts": 1,
        "candidates_per_context": 176,
        "torch_threads": 1,
        "warmup": 3,
        "repeats": 20,
        "models": {},
        "training": {"per_model": training_times(), "execution": execution_times()},
    }
    for model, entry in manifest["selected"].items():
        obj, params = load_model(model, entry, data)
        for _ in range(3):
            infer(model, obj, data, ctx)
        times = []
        for _ in range(20):
            t = time.perf_counter()
            out = infer(model, obj, data, ctx)
            times.append((time.perf_counter() - t) * 1000.0)
        times = np.asarray(times)
        result["models"][model] = {
            "run_id": next(iter(entry["runs"].values()))["run_id"],
            "parameters": params,
            "mean_ms": float(times.mean()),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "output_shape": list(out.shape),
            "circuit": circuit_stats(model, obj),
        }
    out = ROOT / "reports/experiment2/resource_cost.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
