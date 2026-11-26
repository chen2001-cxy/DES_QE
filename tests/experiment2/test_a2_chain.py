"""A2-2 chain regression tests: seen-only metrics and best checkpoint loading."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.quantum.a2_structure import StructureEncoder  # noqa: E402


def _module():
    spec = importlib.util.spec_from_file_location("a2_chain", ROOT / "scripts/experiment2/19_a2_chain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_unseen_perturbation_does_not_change_validation_metrics():
    mod = _module()
    domains = {
        1: {"seen": np.array([1, 4])},
        2: {"seen": np.array([11, 12])},
        3: {"seen": np.array([100, 101])},
    }
    data = SimpleNamespace(domains=domains, label_scale=2.0)
    pred = np.arange(2 * 176, dtype=np.float64).reshape(2, 176)
    labels = pred + 1.0
    unseen = 120
    pred2 = pred.copy(); labels2 = labels.copy()
    pred2[:, unseen] = 1e9; labels2[:, unseen] = -1e9
    a = mod.regret_metrics(pred, labels, data)
    b = mod.regret_metrics(pred2, labels2, data)
    assert a == b
    one = SimpleNamespace(domains=domains, label_scale=1.0)
    raw = mod.regret_metrics(pred, labels, data)
    scaled = mod.regret_metrics(pred, labels, one)
    assert abs(raw["regret"] - 2 * scaled["regret"]) < 1e-12
    assert abs(raw["mae"] - 2 * scaled["mae"]) < 1e-12


def test_encoder_best_is_loaded_instead_of_last():
    mod = _module()
    work = ROOT / "tmp"
    work.mkdir(exist_ok=True)
    path = work / "a2_best_test"
    path.mkdir(exist_ok=True)
    try:
        enc = StructureEncoder().double()
        best = {"encoder": {k: torch.zeros_like(v) for k, v in enc.state_dict().items()}}
        torch.save(best, path / "best.pt")
        enc_last = StructureEncoder().double()
        torch.save({"encoder": enc_last.state_dict()}, path / "last.pt")
        loaded, payload = mod.load_encoder_best(path)
        for p in loaded.parameters():
            assert torch.equal(p, torch.zeros_like(p))
    finally:
        for f in path.glob("*"):
            f.unlink()
        path.rmdir()
