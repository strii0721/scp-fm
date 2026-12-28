"""Compare full-gene W2 with exhaustive assignments on small populations."""

from itertools import permutations

import numpy as np
import pytest

from src.data.pop_fm.pop_dataset import sample_pair
from src.evaluation.pop_fm.metrics.pop_w2 import (
    centered_w2,
    full_w2,
    reference_centered_w2,
    reference_mean_distances,
    reference_w2,
)
from src.evaluation.pop_fm.pop_reference import reference_positions


def _brute_force(u, v):
    u, v = u.astype(float), v.astype(float)
    return min(
        np.sqrt(np.sum((u - v[list(order)]) ** 2) / len(u)) for order in permutations(range(len(v)))
    )


def _center(cells):
    # Remove the large common offset before calculating the mean.
    relative = cells.astype(np.float64) - cells[0]
    return relative - relative.mean(axis=0)


@pytest.mark.parametrize("offset", [0.0, 1e12])
def test_centered_w2_matches_exhaustive_centered_assignments(offset):
    rng = np.random.default_rng(803)
    u, v = rng.normal(size=(2, 3, 4, 11)) + offset
    expected = [_brute_force(_center(a), _center(b)) for a, b in zip(u, v, strict=True)]
    values = centered_w2(u, v, full_w2(u, v))
    assert values.shape == (3,)
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("shift", [1, 1e12])
def test_centered_w2_removes_gene_shifts_without_removing_shape(shift):
    # Two rounds have the same gene shift. Only the second changes cell-to-cell variation.
    u = np.zeros((2, 4, 2))
    u[:, :, 0] = [0, 1, 2, 3]
    v = u[:, ::-1] + shift
    v[1, :, 1] += [-1, 1, -1, 1]
    np.testing.assert_allclose(centered_w2(u, v, full_w2(u, v)), [0, 1], atol=1e-12)


def test_full_w2_uses_all_genes_and_one_to_one_assignment():
    rng = np.random.default_rng(71)
    x, y = rng.random((2, 3, 4, 13), dtype=np.float32)
    y[1] = x[1, ::-1]
    y[2] = x[2]
    y[2, :, -1] += 2.0
    expected = [_brute_force(a, b) for a, b in zip(x, y, strict=True)]
    scores = full_w2(x, y)
    assert scores.dtype == np.float64 and scores.shape == (3,)
    np.testing.assert_allclose(scores, expected, rtol=1e-13, atol=1e-14)
    assert scores[1] == 0
    assert scores[2] == pytest.approx(2.0)


def test_full_w2_handles_cancellation_and_invalid_inputs():
    x = np.array([[[1e12, 1.0], [1e12, 2.0], [1e12, 1.0]]])
    y = x[:, ::-1].copy()
    y[0, 0, 1] += 0.001
    score = full_w2(x, y)[0]
    assert score > 0
    assert score == pytest.approx(_brute_force(x[0], y[0]), rel=1e-14)
    np.testing.assert_array_equal(full_w2(x, x), [0.0])
    for invalid in (score, [np.nan], [-1.0], [0.0]):
        with pytest.raises(ValueError):
            centered_w2(x, y, invalid)
    for invalid in (x[:, :-1], x[:, :0], x[0], x * np.nan, x * np.inf):
        with pytest.raises(ValueError):
            full_w2(x, invalid)


@pytest.mark.parametrize("large_offset", [False, True])
def test_reference_w2_reuses_draws_and_matches_both_cache_paths(large_offset):
    rng = np.random.default_rng(320)
    x = rng.normal(size=(43, 11)).astype(np.float32)
    if large_offset:
        x = x.astype(np.float64) + 1e12
    # Unsorted, non-contiguous row IDs make accidental use of positions as IDs visible.
    order = rng.permutation(len(x))
    pools = (order[:7], order[7:16])
    ids = sample_pair(pools, 4, 3, [7])
    positions = reference_positions(pools, ids, 11, [9])
    expected = np.empty((3, 11, 1))
    centered = np.empty_like(expected)
    means = np.empty_like(expected)
    for r, plan in enumerate(positions):
        for b, pair in enumerate(plan):
            c = x[np.concatenate([pools[s][pair[s]] for s in range(2)])]
            y = x[ids[1, r]]
            expected[r, b, 0] = _brute_force(c, y)
            means[r, b, 0] = np.linalg.norm((c.astype(float) - y).mean(axis=0))
            centered[r, b, 0] = _brute_force(_center(c), _center(y))

    for batch_size in (1, 3, 16):
        result = reference_w2(x, pools, ids, positions, batch_size)
        assert result.shape == (3, 11, 1) and result.dtype == np.float64
        np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-14)
        mean_only = reference_mean_distances(x, pools, ids, positions, batch_size)
        assert set(mean_only) == {"mean_l2"}
        np.testing.assert_allclose(mean_only["mean_l2"], means, rtol=1e-12, atol=1e-13)
        values = reference_centered_w2(x, pools, ids, positions, result, batch_size)
        assert values.shape == (3, 11, 1)
        np.testing.assert_allclose(values, centered, rtol=1e-12, atol=1e-13)

    with pytest.raises(ValueError):
        reference_w2(x, pools, ids, positions, 0)
    with pytest.raises(ValueError):
        reference_centered_w2(x, pools, ids, positions, result.repeat(2, axis=-1), 3)
