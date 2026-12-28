"""Exact all-gene distances and signed MMD² for resamples of one fixed input."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from src.evaluation.pop_fm.metrics.pop_mmd import _within, get_bandwidths
from src.evaluation.pop_fm.metrics.pop_w2 import _centered_distance, _squared_distances


def _transport(cost, counts):
    """Keep one self-match at i only when every j→i→k can be replaced by j→k.

    The replacement and i→i preserve both marginals. Squared distances need
    not satisfy this inequality, so check every pivot before reducing the
    assignment. All other copies stay in the exact linear assignment.
    """
    n = len(cost)
    safe = np.array(
        [np.all(cost <= col[:, None] + row) for col, row in zip(cost.T, cost)]
    )
    indices = np.arange(n)
    values = np.zeros(len(counts))
    for r, multiplicities in enumerate(counts):
        fixed = safe & (multiplicities > 0)
        right = indices[~fixed]
        if not len(right):
            continue
        left = np.repeat(indices, multiplicities - fixed)
        matrix = cost[left[:, None], right]
        reduced = matrix - matrix.min(axis=0)
        i, j = linear_sum_assignment(reduced)
        values[r] = np.sqrt(matrix[i, j].sum() / n)
    return values


def _mean_shift(x, cost, counts):
    # The weights sum to zero, so w.T @ cost @ w = -2 ||w.T @ x||².
    weights = (counts - 1) / len(x)
    shift2 = -0.5 * np.einsum("ij,ij->i", weights @ cost, weights)
    # Fall back to direct mean differences when the quadratic form cancels.
    tol = np.sqrt(np.finfo(float).eps) * cost.max()
    for r in np.flatnonzero(shift2 <= tol):
        delta = weights[r] @ x
        shift2[r] = delta @ delta
    return shift2


def _mmd(cost, counts, widths):
    kernel = np.zeros_like(cost)
    for width in widths:
        kernel += np.exp(cost * (-0.5 / width**2))
    kernel /= len(widths)
    n = len(cost)
    # Remove exactly n self pairs. Two draws of the same cell at different
    # positions still contribute their kernel value, including in the cross term.
    total = np.einsum("ij,ij->i", counts @ kernel, counts)
    within = (total - n) / (n * (n - 1))
    cross = counts @ kernel.sum(axis=1) / n**2
    return within + _within(kernel) - 2 * cross


def bootstrap_cpu(x, positions, stats):
    """Compare X[positions[r]] with X, returning one float64 vector per metric."""
    x, draws = np.asarray(x, dtype=np.float64), np.asarray(positions)
    if x.ndim != 2 or len(x) < 2 or not x.size:
        raise ValueError("Expected at least two cells in [cell, gene] input")
    if (
        draws.ndim != 2
        or draws.shape[1] != len(x)
        or not draws.size
        or draws.dtype.kind not in "iu"
        or draws.min() < 0
        or draws.max() >= len(x)
    ):
        raise ValueError("Expected in-range integer positions [replicate, cell]")
    widths = get_bandwidths(stats)
    counts = np.zeros(draws.shape, dtype=np.int64)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    with threadpool_limits(limits=1, user_api="blas"):
        # A common translation leaves all four metrics invariant.
        x = x - x[0]
        cost = _squared_distances(x, x)
        w2 = _transport(cost, counts)
        shift2 = _mean_shift(x, cost, counts)
        return {
            "w2": w2,
            "centered_w2": _centered_distance(w2, shift2, lambda i: (x[draws[i]], x)),
            "mean_l2": np.sqrt(shift2),
            "mmd2": _mmd(cost, counts, widths),
        }
