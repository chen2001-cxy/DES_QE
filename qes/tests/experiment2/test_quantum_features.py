"""Feature/split checks for PQC V1 (no training)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qe.paths import RepoRoot  # noqa: E402

ROOT = RepoRoot()

from qe.quantum.features import (  # noqa: E402
    angle_map,
    build_quantum_features,
    fit_label_scale_train,
    fit_standardizer,
    load_cache,
    split_cache,
    unseen_combination_index,
)

CACHE = ROOT / "reports" / "09_set_cache_full_088cac8d.npz"


def _cache():
    if not CACHE.exists():
        pytest.skip("METR-LA set cache is not available")
    return load_cache(CACHE)


def test_feature_shape_and_empty_set_summary():
    data = _cache()
    features = build_quantum_features(data["z"], data["masks"])
    assert features.shape == (414, 176, 6)
    empty = features[0, 0]
    assert np.allclose(empty[:5], 0.0)
    assert np.isclose(empty[5], data["z"][0, 0, 10])


def test_split_counts_and_unseen_index():
    data = _cache()
    split = split_cache(data["ctx"])
    assert int(split.train.sum()) == 216
    assert int(split.val.sum()) == 108
    assert int(split.eval.sum()) == 90
    holdout = unseen_combination_index(data["masks"])
    assert int(holdout.sum()) == 35
    assert not holdout[0]
    sizes = data["masks"][0].sum(axis=1)
    assert int((holdout & (sizes == 1)).sum()) == 2
    assert int((holdout & (sizes == 2)).sum()) == 9
    assert int((holdout & (sizes == 3)).sum()) == 24


def test_unseen_preprocessing_is_isolated():
    data = _cache()
    features = build_quantum_features(data["z"], data["masks"])
    split = split_cache(data["ctx"])
    holdout = unseen_combination_index(data["masks"])
    seen = ~holdout
    full = fit_standardizer(features[split.train])
    isolated = fit_standardizer(features[split.train], keep_subsets=seen)
    assert not np.allclose(full.mean, isolated.mean)
    expected = features[split.train][:, seen].mean(axis=(0, 1), keepdims=True)
    assert np.allclose(isolated.mean, expected)
    scale_full = fit_label_scale_train(data["labels"][split.train])
    scale_seen = fit_label_scale_train(data["labels"][split.train], keep_subsets=seen)
    assert not np.isclose(scale_full, scale_seen)


def test_standardizer_and_angle_map_are_finite():
    data = _cache()
    features = build_quantum_features(data["z"], data["masks"])
    split = split_cache(data["ctx"])
    scaler = fit_standardizer(features[split.train])
    transformed = scaler.transform(features[split.train])
    angles = angle_map(transformed)
    assert np.isfinite(transformed).all()
    assert np.isfinite(angles).all()
    assert np.abs(angles).max() <= np.pi / 2 + 1e-12
