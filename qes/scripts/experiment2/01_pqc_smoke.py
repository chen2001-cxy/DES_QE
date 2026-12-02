"""PQC V1 smoke check on METR-LA cache.

This is only a wiring/differentiability check, not a model comparison.
It uses a few training contexts and a single optimizer step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.classical import SameInputMLP  # noqa: E402
from qe.quantum.features import (  # noqa: E402
    build_quantum_features,
    unseen_combination_index,
    fit_label_scale_train,
    fit_standardizer,
    load_cache,
    split_cache,
)
from qe.quantum.pqc import PQCConfig, PQCSetModel  # noqa: E402
from qe.sets_scaling import to_scaled  # noqa: E402

DEFAULT_CACHE = ROOT / "reports" / "09_set_cache_full_088cac8d.npz"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--contexts", type=int, default=4)
    parser.add_argument("--subset", type=int, default=1)
    parser.add_argument("--layers", type=int, default=2)
    args = parser.parse_args(argv)

    cache_path = Path(args.cache)
    if not cache_path.exists():
        print(f"missing cache: {cache_path}", file=sys.stderr)
        return 1
    data = load_cache(cache_path)
    features = build_quantum_features(data["z"], data["masks"])
    split = split_cache(data["ctx"])
    holdout = unseen_combination_index(data["masks"])
    seen = ~holdout
    subset = args.subset if seen[args.subset] else int(np.flatnonzero(seen & (data["masks"][0].sum(axis=1) > 0))[0])
    scaler = fit_standardizer(features[split.train], keep_subsets=seen)
    x = scaler.transform(features[split.train][: args.contexts, subset])
    empty = scaler.transform(features[split.train][: args.contexts, 0])
    y = data["labels"][split.train][: args.contexts, subset]
    scale = fit_label_scale_train(data["labels"][split.train], keep_subsets=seen)
    xt = torch.tensor(x, dtype=torch.float64)
    et = torch.tensor(empty, dtype=torch.float64)
    yt = torch.tensor(to_scaled(y, scale), dtype=torch.float64)

    pqc = PQCSetModel(PQCConfig(n_qubits=6, n_layers=args.layers, ring=True))
    mlp = SameInputMLP(hidden=8).double()
    for name, model in (("pqc", pqc), ("mlp", mlp)):
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        opt.zero_grad()
        pred = model(xt, et)
        loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        grad = next(p for p in model.parameters() if p.grad is not None).grad
        opt.step()
        print(f"{name}: subset={subset} n={len(x)} loss={loss.item():.6f} grad_norm={grad.norm().item():.6f}")
    print("smoke only; no formal result")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
