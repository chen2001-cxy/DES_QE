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

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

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


def test_resume_progress_prefers_last_checkpoint():
    import importlib.util
    spec = importlib.util.spec_from_file_location("a2_full", ROOT / "scripts/experiment2/20_a2_full.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    path = ROOT / "tmp" / "a2_resume_progress"
    path.mkdir(parents=True, exist_ok=True)
    try:
        torch.save({"epoch": 10, "history": [], "best": {}}, path / "last.pt")
        (path / "metrics.json").write_text('{"completed_epochs": 5}', encoding="utf-8")
        assert mod.remaining(path, 150) == 139
        (path / "metrics.json").unlink()
        assert mod.remaining(path, 150) == 139
        torch.save({"epoch": 149, "history": [], "best": {}}, path / "last.pt")
        assert mod.remaining(path, 150) == 0
    finally:
        for f in path.glob("*"):
            f.unlink()
        path.rmdir()


def test_epoch_window_cannot_exceed_target():
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("a2_chain", ROOT / "scripts/experiment2/19_a2_chain.py")
    mod = module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.training_end(10, 150, 150) == 150
    assert mod.training_end(10, 150, 12) == 12
    assert mod.training_end(150, 10, 150) == 150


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
