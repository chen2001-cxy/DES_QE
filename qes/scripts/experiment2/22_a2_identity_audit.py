"""Read-only identity audit for A2 formal training and L1 evaluation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe import io as qe_io  # noqa: E402
from qe.quantum.a2_structure import load_structure_data  # noqa: E402
from qe.quantum.experiment import per_context_regret  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    run = ROOT / "runs/experiment2/a2/full_58a16e872d554b84"
    manifest_path = run / "selection_manifest.json"
    l1 = ROOT / "reports/experiment2/a2/l1_eval"
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads((l1 / "summary.json").read_text(encoding="utf-8"))
    checks = {}
    # frozen selection and 9 selected heads
    heads = {}
    for s in (0, 1, 2):
        e = man["E_MLP_selection"]["checkpoints"][str(s)]
        heads[f"EMLP_s{s}"] = (ROOT / e["path"], e["checkpoint_sha256"])
        for arm in ("E-PQC-0", "E-PQC-C"):
            e = man["PQC_selection"]["checkpoints"][arm][str(s)]
            heads[f"{arm}_s{s}"] = (ROOT / e["path"], e["checkpoint_sha256"])
    for name, (p, expected) in heads.items():
        checks[name] = {"path": str(p), "ok": p.exists() and sha(p) == expected,
                        "sha256": sha(p) if p.exists() else None}
    # M6 three checkpoints
    for s, key in enumerate(("seed0", "seed1", "seed2")):
        p = ROOT / man["M6"]["checkpoint_paths"][key]
        checks[f"M6_s{s}"] = {"path": str(p), "ok": sha(p) == man["M6"]["checkpoint_sha256"][key],
                              "sha256": sha(p)}
    # predictions recomputation
    sd = load_structure_data(ROOT / "reports/09_set_cache_full_088cac8d.npz",
                             ROOT / "data_processed/metr_la_v2/adj_sym_noloop.npy")
    ev = np.flatnonzero(sd.data.split.eval)
    labels = sd.data.labels[ev]
    pred = np.load(l1 / "predictions.npz")
    recomputed = {}
    for model in ("M6", "EMLP", "E-PQC-0", "E-PQC-C"):
        vals = []
        for s in (0, 1, 2):
            p = pred[f"{model}_{s}"]
            r = np.mean([per_context_regret(p, labels, sd.data.domains[k]["full"]) for k in (1, 2, 3)], axis=0)
            vals.append(float(r.mean()))
        recomputed[model] = float(np.mean(vals))
    checks["predictions"] = {"sha256": sha(l1 / "predictions.npz"),
                             "contexts": int(len(ev)), "days": sorted(set(np.rint(sd.data.ctx[ev, 0] * 11).astype(int).tolist()))}
    checks["summary"] = {"sha256": sha(l1 / "summary.json")}
    checks["selection_manifest"] = {"sha256": sha(manifest_path)}
    checks["config_normalized"] = {"sha256": qe_io.sha256_file_normalized(ROOT / "configs/experiment2/a2_formal.yaml")}
    checks["cache"] = {"sha256": sha(ROOT / "reports/09_set_cache_full_088cac8d.npz")}
    checks["graph"] = {"sha256": sha(ROOT / "data_processed/metr_la_v2/adj_sym_noloop.npy")}
    checks["recomputed_regrets"] = recomputed
    checks["summary_regrets"] = {m: summary["models"][m]["mean_regret"] for m in recomputed}
    checks["regret_max_abs_diff"] = max(abs(recomputed[m] - summary["models"][m]["mean_regret"]) for m in recomputed)
    checks["evaluation_contexts_ok"] = len(ev) == 90
    checks["selected_heads_ok"] = all(v["ok"] for k, v in checks.items() if k.endswith(tuple(f"_s{i}" for i in (0, 1, 2))))
    checks["ok"] = (checks["selected_heads_ok"] and checks["evaluation_contexts_ok"]
                    and checks["regret_max_abs_diff"] < 1e-12
                    and checks["summary"]["sha256"] == "91d6219007a62eae9db9b8321dfb1374cbb84c6bded7d000e695d5287c0bb59c")
    out = l1 / "identity_audit.json"
    out.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in checks.items() if k not in ("M6_s0", "M6_s1", "M6_s2")}, ensure_ascii=False, indent=2))
    print("audit", out)
    return 0 if checks["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
