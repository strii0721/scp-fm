"""Exact W2 on equally weighted cells in the complete gene-expression space."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def _squared_distances(a, b):
    """Gram identity without an [n, n, genes] difference tensor."""
    u = np.asarray(a, dtype=np.float64)
    v = u if a is b else np.asarray(b, dtype=np.float64)
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("Expected finite gene expression")
    uu = np.einsum("ij,ij->i", u, u)
    vv = uu if u is v else np.einsum("ij,ij->i", v, v)
    cost = u @ v.T
    cost *= -2.0
    cost += uu[:, None]
    cost += vv[None, :]
    # Subtracting nearly equal norms loses precision. Recompute affected rows
    # from direct differences so even distinct near-neighbours remain distinct.
    close = cost <= np.sqrt(np.finfo(float).eps) * max(uu.max(), vv.max())
    if u is v:
        np.fill_diagonal(cost, 0)
        np.fill_diagonal(close, False)
    rows = close.any(axis=1)
    if rows.any():
        cost[rows] = cdist(u[rows], v, metric="sqeuclidean")
    return cost


def _w2(cost):
    # Subtracting row and column minima speeds up the assignment without
    # changing its solution. Evaluate it on the original squared distances.
    reduced = cost - cost.min(axis=1, keepdims=True)
    reduced -= reduced.min(axis=0, keepdims=True)
    i, j = linear_sum_assignment(reduced)
    return np.sqrt(cost[i, j].mean())


def full_w2(u, v):
    """Return one exact W2 per pair of [round, cell, gene] populations."""
    u, v = np.asarray(u), np.asarray(v)
    if u.ndim != 3 or u.shape != v.shape or not u.size:
        raise ValueError("Expected equally shaped nonempty [round, cell, gene] arrays")
    with threadpool_limits(limits=1, user_api="blas"):
        return np.array([_w2(_squared_distances(a, b)) for a, b in zip(u, v, strict=True)])


def _round_costs(x, fixed, draws, batch_size):
    """For large pools only cache cells used this round against the fixed X,Y."""
    unique, inverse = np.unique(draws, return_inverse=True)
    cells = np.asarray(x[fixed], dtype=np.float64)
    costs = np.empty((len(unique), len(cells)))
    for start in range(0, len(unique), batch_size):
        block = slice(start, start + batch_size)
        costs[block] = _squared_distances(x[unique[block]], cells)
    return costs, inverse.reshape(draws.shape)


def reference_w2(expression, pools, ids, positions, batch_size):
    """Score prevalidated draws of C against both X and Y, [round, replicate, side].

    ids are raw cell rows, positions are offsets within their respective pools.
    No reference draws or assignment costs are shared across conditions.
    """
    if ids.ndim != 3 or ids.shape[0] != 2 or not ids.size or ids.shape[-1] % 2:
        raise ValueError("Expected paired, even-sized populations")
    _, rounds, n = ids.shape
    if (
        batch_size < 1
        or positions.ndim != 4
        or not positions.size
        or positions.shape != (rounds, positions.shape[1], 2, n // 2)
    ):
        raise ValueError("Invalid reference positions or batch size")

    pool = np.concatenate(pools)
    out = np.empty((*positions.shape[:2], 2), dtype=np.float64)
    with threadpool_limits(limits=1, user_api="blas"):
        # Share a Gram table only if it saves work across rounds and fits the
        # cost-matrix budget for one batch of paired assignments.
        cache = None
        if len(pool) <= ids.size and len(pool) ** 2 <= batch_size * 2 * n**2:
            rows = np.sort(pool)
            cells = np.asarray(expression[rows], dtype=np.float64)
            cache = _squared_distances(cells, cells)
            del cells
        for r, plan in enumerate(positions):
            fixed = ids[:, r].reshape(-1)
            draws = np.concatenate([pools[s][plan[:, s]] for s in range(2)], axis=1)
            if cache is None:
                cost, indices = _round_costs(expression, fixed, draws, batch_size)
            else:
                cost = cache[np.searchsorted(rows, fixed)].T
                indices = np.searchsorted(rows, draws)
            for side, matrix in enumerate(np.split(cost, 2, axis=1)):
                matrix = np.ascontiguousarray(matrix)
                for b, indices_b in enumerate(indices):
                    out[r, b, side] = _w2(matrix[indices_b])
    return out
