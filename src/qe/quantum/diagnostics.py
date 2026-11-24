"""Read-only diagnostics for set-utility interactions."""

from __future__ import annotations

import itertools
import numpy as np


def subset_index_map(subsets) -> dict:
    """Map a set of node ids to its candidate row index."""
    return {tuple(sorted(int(x) for x in s)): i for i, s in enumerate(subsets)}


def second_order_interactions(labels: np.ndarray, subsets) -> np.ndarray:
    """Per-context absolute I2 values.

    I2(i,j) = U(ij) - U(i) - U(j) + U(empty).
    """
    lookup = subset_index_map(subsets)
    pairs = [key for key in lookup if len(key) == 2]
    empty = lookup[()]
    out = np.zeros((len(labels), len(pairs)), dtype=np.float64)
    for row, values in enumerate(labels):
        for col, (i, j) in enumerate(pairs):
            out[row, col] = (
                values[lookup[(i, j)]]
                - values[lookup[(i,)]]
                - values[lookup[(j,)]]
                + values[empty]
            )
    return out


def mean_abs_i2(labels: np.ndarray, subsets) -> np.ndarray:
    return np.mean(np.abs(second_order_interactions(labels, subsets)), axis=1)


def third_order_interactions(labels: np.ndarray, subsets) -> np.ndarray:
    """Per-context absolute I3 values.

    I3(i,j,k) = U(ijk) - U(ij) - U(ik) - U(jk) + U(i) + U(j) + U(k) - U(empty).
    """
    lookup = subset_index_map(subsets)
    triples = [key for key in lookup if len(key) == 3]
    empty = lookup[()]
    out = np.zeros((len(labels), len(triples)), dtype=np.float64)
    for row, values in enumerate(labels):
        for col, (i, j, k) in enumerate(triples):
            out[row, col] = (
                values[lookup[(i, j, k)]]
                - values[lookup[(i, j)]]
                - values[lookup[(i, k)]]
                - values[lookup[(j, k)]]
                + values[lookup[(i,)]]
                + values[lookup[(j,)]]
                + values[lookup[(k,)]]
                - values[empty]
            )
    return out


def mean_abs_i3(labels: np.ndarray, subsets) -> np.ndarray:
    return np.mean(np.abs(third_order_interactions(labels, subsets)), axis=1)
