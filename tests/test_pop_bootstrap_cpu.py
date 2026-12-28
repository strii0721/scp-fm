"""Verify all-gene bootstrap errors against explicit, repeated rows."""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.evaluation.pop_fm.bootstrap.pop_bootstrap_cpu import bootstrap_cpu

STATS = {"mmd_bandwidths": np.array([0.5, 1.0, 2.0])}


def direct(x, y, widths):
    def distance(a, b):
        costs = cdist(a, b, "sqeuclidean")
        return np.sqrt(costs[linear_sum_assignment(costs)].mean())

    def similarity(a, b):
        d2 = cdist(a, b, "sqeuclidean")
        return np.mean([np.exp(-d2 / (2 * sigma**2)) for sigma in widths], axis=0)

    x, y = x.astype(float), y.astype(float)
    off = ~np.eye(len(x), dtype=bool)
    return {
        "w2": distance(x, y),
        "centered_w2": distance(x - x.mean(0), y - y.mean(0)),
        "mean_l2": np.linalg.norm(x.mean(0) - y.mean(0)),
        "mmd2": similarity(x, x)[off].mean()
        + similarity(y, y)[off].mean()
        - 2 * similarity(x, y).mean(),
    }


@pytest.mark.parametrize("n,genes", [(5, 2), (13, 9), (128, 6836)])
def test_resamples_match_explicit_rows(n, genes):
    rng = np.random.default_rng(479)
    x = rng.normal(size=(n, genes)).astype(np.float32)
    positions = rng.integers(n, size=(5, n), dtype=np.uint8)
    positions[0] = np.arange(n)
    positions[1] = 0
    widths = np.sqrt(genes) * STATS["mmd_bandwidths"]
    actual = bootstrap_cpu(x, positions, {"mmd_bandwidths": widths})
    assert actual["mmd2"][0] < 0
    expected = [direct(x[row], x, widths) for row in positions]
    assert actual.keys() == expected[0].keys()
    for name, values in actual.items():
        assert values.dtype == np.float64 and values.shape == (5,)
        np.testing.assert_allclose(values, [row[name] for row in expected], atol=1e-12)


def test_common_cells_are_not_necessarily_matched_to_themselves():
    # 0,0,1 -> 0,1,2. Sending 0 directly to 2 would cost 4 instead of 2.
    x = np.arange(3)[:, None]
    positions = np.array([[0, 0, 1], [1, 0, 0]])
    result = bootstrap_cpu(x, positions, STATS)
    np.testing.assert_allclose(result["w2"], np.sqrt(2 / 3))
    np.testing.assert_allclose(result["centered_w2"], np.sqrt(2 / 9))


def test_near_equal_means_and_repeated_input_cells():
    x = 1e8 + np.array([0, 1, 1, 2 + 1e-6])[:, None]
    positions = np.array([[0, 0, 3, 3], [1, 1, 2, 2]])
    scores = bootstrap_cpu(x, positions, STATS)
    for i, row in enumerate(positions):
        expected = direct(x[row] - x[0], x - x[0], STATS["mmd_bandwidths"])
        for key, value in expected.items():
            assert scores[key][i] == pytest.approx(value, abs=1e-12)
    for values in bootstrap_cpu(np.ones_like(x), positions, STATS).values():
        np.testing.assert_array_equal(values, 0)


@pytest.mark.parametrize("positions", [[[0, 2]], [[-1, 0]], [[0.0, 1.0]], [[0]], []])
def test_invalid_draws(positions):
    with pytest.raises(ValueError, match="positions"):
        bootstrap_cpu(np.ones((2, 1)), positions, STATS)
