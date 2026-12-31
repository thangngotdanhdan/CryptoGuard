"""Synthetic comparisons with an independent grouped implementation."""

import numpy as np
import pytest
from m411_controls import controls, temporal_gain


@pytest.mark.parametrize("seed", [42, 123, 2024])
def test_positive_groups(seed):
    g = np.array([1, 0, 2, 5, 4, 6, 7, 0, 5, 4, 1, 2, 4, 4])
    d = np.array([[1, 2], [2, 1]] * 5 + [[3, 0], [2, 1], [0, 5], [0, 5]])
    original = g.copy()
    r, p = controls(g, d, 8, seed)
    np.testing.assert_array_equal(g, original)
    assert np.any(g != p)
    np.testing.assert_array_equal(g == 0, p == 0)
    np.testing.assert_array_equal(r, np.where(g == 0, 1, 1.5))
    keys = np.random.default_rng([410, seed, 8]).permutation(len(g))
    for pair in np.unique(d, axis=0):
        ix = np.flatnonzero((d == pair).all(axis=1) & (g > 0))
        assert list(p[ix]) == [g[i] for i in sorted(ix, key=keys.__getitem__)]
    for weights in d.T:
        np.testing.assert_array_equal(np.bincount(g, weights), np.bincount(p, weights))
    np.testing.assert_array_equal(p, controls(g, d, 8, seed)[1])


def test_cold_and_constant():
    np.testing.assert_array_equal(temporal_gain([0, 4, 8]), [1, 1.5, 1.25])
    for g in ([0, 0], [2, 2], [1, 0]):
        np.testing.assert_array_equal(controls(g, [[1, 0], [1, 0]], 4, 42)[1], g)


@pytest.mark.parametrize(
    "g,d,c,s",
    [
        ([2], [[1, 2]], 2, 42),
        ([-1], [[1, 0]], 2, 42),
        ([0], [[0, 0]], 2, 42),
        ([0], [[0, 1]], 35, 42),
        ([0], [[0, 1]], 2, 3),
    ],
)
def test_reject(g, d, c, s):
    with pytest.raises(ValueError):
        controls(g, d, c, s)
