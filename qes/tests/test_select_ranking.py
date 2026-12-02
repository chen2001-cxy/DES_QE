"""E-1：α=0 直接排序实现与旧贪婪实现的等价性单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from qe.select import select_greedy_online, select_greedy_ranking


def _setup(n: int = 8, steps: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(steps, n))
    valid = np.ones((steps, n), dtype=bool)
    variability = np.abs(rng.normal(size=n)) + 0.1
    return values, valid, variability


def _both(values, valid, variability, k: int, gamma: float = 0.9):
    laplacian = np.eye(values.shape[1])
    old = select_greedy_online(laplacian, 0.0, 0.6, k, values, valid, variability, gamma=gamma)
    new = select_greedy_ranking(laplacian, 0.0, 0.6, k, values, valid, variability, gamma=gamma)
    return old, new


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("k_ratio", [1, 4, None])
def test_masks_match_online(seed: int, k_ratio) -> None:
    values, valid, variability = _setup(seed=seed)
    n = values.shape[1]
    k = k_ratio or n
    old, new = _both(values, valid, variability, k)
    assert np.array_equal(old.masks, new.masks)


def test_ties_pick_lowest_index() -> None:
    values, valid, _ = _setup(n=6, steps=10)
    variability = np.ones(6)
    old, new = _both(values, valid, variability, k=2)
    assert np.array_equal(old.masks, new.masks)
    assert np.array_equal(np.flatnonzero(new.masks[0]), np.array([0, 1]))


def test_zero_weights_fallback() -> None:
    values, valid, _ = _setup(n=5, steps=6)
    variability = np.zeros(5)
    old, new = _both(values, valid, variability, k=2)
    assert np.array_equal(old.masks, new.masks)
    assert np.array_equal(np.flatnonzero(new.masks[0]), np.array([0, 1]))


def test_missing_observations_do_not_reset_age() -> None:
    rng = np.random.default_rng(7)
    values, _, variability = _setup(n=6, steps=60)
    valid = rng.random((60, 6)) > 0.4
    old, new = _both(values, valid, variability, k=3)
    assert np.array_equal(old.masks, new.masks)


def test_age_state_exceeds_cap() -> None:
    values, _, variability = _setup(n=4, steps=1100)
    valid = np.zeros((1100, 4), dtype=bool)  # 从不观测：age 单调增长，指数按 1000 截断
    old, new = _both(values, valid, variability, k=2)
    assert np.array_equal(old.masks, new.masks)


def test_near_ties_nextafter() -> None:
    values, valid, _ = _setup(n=6, steps=5)
    variability = np.ones(6)
    variability[3] = np.nextafter(1.0, np.inf)  # 比并列值大 1 ulp
    old, new = _both(values, valid, variability, k=1)
    assert np.array_equal(old.masks, new.masks)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"alpha": 0.05}, "α=0"),
        ({"beta": 1.0}, "β"),
        ({"beta": 0.0}, "β"),
        ({"k": 0}, "K"),
        ({"k": 9}, "K"),
        ({"gamma": 1.0}, "γ"),
        ({"mode": "activity"}, "staleness"),
    ],
)
def test_guards(kwargs, message) -> None:
    values, valid, variability = _setup(n=8, steps=3)
    params = {"alpha": 0.0, "beta": 0.6, "k": 2, "gamma": 0.9, "mode": "staleness"}
    params.update(kwargs)
    with pytest.raises(ValueError, match=message):
        select_greedy_ranking(
            np.eye(8), params["alpha"], params["beta"], params["k"], values, valid,
            variability, gamma=params["gamma"], mode=params["mode"],
        )


@pytest.mark.parametrize("bad", [np.array([1.0, -0.1, 1.0, 1.0]), np.array([1.0, np.nan, 1.0, 1.0])])
def test_variability_guard(bad) -> None:
    values, valid, _ = _setup(n=4, steps=3)
    with pytest.raises(ValueError, match="variability"):
        select_greedy_ranking(np.eye(4), 0.0, 0.6, 2, values, valid, bad)


def test_record_timings_does_not_change_masks() -> None:
    values, valid, variability = _setup(n=6, steps=15)
    laplacian = np.eye(6)
    plain = select_greedy_ranking(laplacian, 0.0, 0.6, 2, values, valid, variability)
    timed = select_greedy_ranking(
        laplacian, 0.0, 0.6, 2, values, valid, variability, record_timings=True
    )
    assert np.array_equal(plain.masks, timed.masks)
    assert len(timed.meta["per_step_seconds"]) == 15
