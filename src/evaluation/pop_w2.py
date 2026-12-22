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
        return np.array(
            [_w2(_squared_distances(a, b)) for a, b in zip(u, v, strict=True)]
        )


def _round_costs(x, fixed, draws, batch_size):
    """For large pools only cache cells used this round against the fixed Y."""
    unique, inverse = np.unique(draws, return_inverse=True)
    cells = np.asarray(x[fixed], dtype=np.float64)
    costs = np.empty((len(unique), len(cells)))
    for start in range(0, len(unique), batch_size):
        block = slice(start, start + batch_size)
        costs[block] = _squared_distances(x[unique[block]], cells)
    return costs, inverse.reshape(draws.shape)


def reference_w2(expression, pools, ids, positions, batch_size):
    """Score prevalidated draws of C against Y, returning [round, replicate, 1].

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
    out = np.empty((*positions.shape[:2], 1), dtype=np.float64)
    with threadpool_limits(limits=1, user_api="blas"):
        # For small pools, cache only costs with cells used in Y across rounds.
        y_rows = np.unique(ids[1])
        cache = None
        if len(pool) <= ids.size and len(pool) * len(y_rows) <= batch_size * n**2:
            rows = np.sort(pool)
            cache = _squared_distances(expression[rows], expression[y_rows])
        for r, plan in enumerate(positions):
            fixed = ids[1, r]
            draws = np.concatenate([pools[s][plan[:, s]] for s in range(2)], axis=1)
            if cache is None:
                cost, indices = _round_costs(expression, fixed, draws, batch_size)
            else:
                cost = cache[:, np.searchsorted(y_rows, fixed)]
                indices = np.searchsorted(rows, draws)
            matrix = np.ascontiguousarray(cost)
            for b, indices_b in enumerate(indices):
                out[r, b, 0] = _w2(matrix[indices_b])
    return out


def _centered_distance(w2, shift2, samples):
    """Subtract the squared mean shift before taking the per-draw square root."""
    if not np.isfinite(w2).all() or (w2 < 0).any() or not np.isfinite(shift2).all():
        raise ValueError("Invalid W2 or mean displacement")
    squared = np.square(w2)
    residual = squared - shift2
    # A nearly pure translation loses precision in the subtraction. Only those
    # draws require explicit centering and a fresh assignment.
    tolerance = np.sqrt(np.finfo(float).eps) * squared
    out = np.sqrt(np.maximum(residual, 0.0))
    for i in np.flatnonzero(residual <= tolerance):
        u, v = (np.asarray(x, dtype=np.float64) for x in samples(i))
        if residual[i] < -tolerance[i]:
            # Exclude cancellation in the pooled inner products before rejecting a draw.
            diff = (u - v).mean(axis=0)
            if diff @ diff > squared[i] + tolerance[i]:
                raise ValueError("W2 is smaller than the distance between the means")
        u, v = u - u[0], v - v[0]
        out[i] = _w2(_squared_distances(u - u.mean(axis=0), v - v.mean(axis=0)))
    return out


def mean_distances(u, v, *, w2=None):
    """All-gene mean error per round, optionally sharing the shift with centered W2."""
    u, v = np.asarray(u), np.asarray(v)
    if u.ndim != 3 or u.shape != v.shape or not u.size:
        raise ValueError("Expected matching populations [round, cell, gene]")
    # Subtract first to cancel any large common offset. The mean difference
    # is invariant to cell order and does not require a cell correspondence.
    diff = np.stack(
        [
            np.subtract(a, b, dtype=np.float64).mean(axis=0)
            for a, b in zip(u, v, strict=True)
        ]
    )
    shift2 = np.einsum("ij,ij->i", diff, diff)
    if not np.isfinite(shift2).all():
        raise ValueError("Expected finite gene means")
    result = {"mean_l2": np.sqrt(shift2)}
    if w2 is not None:
        w2 = np.asarray(w2, dtype=np.float64)
        if w2.shape != (len(u),):
            raise ValueError("Expected one W2 per round")
        result["centered_w2"] = _centered_distance(w2, shift2, lambda i: (u[i], v[i]))
    return result


def centered_w2(u, v, w2):
    """Center the complete gene space, using the matched full W2 for each round."""
    return mean_distances(u, v, w2=w2)["centered_w2"]


def reference_mean_distances(expression, pools, ids, positions, batch_size, *, w2=None):
    """Compute mean distances for C and Y and optionally center their known W2.

    For small pools the squared distance between means is the sum of two
    within-sample mean inner products minus twice the cross-sample mean.
    This avoids materializing a [replicate, cell, gene] tensor.
    """
    if w2 is not None:
        w2 = np.asarray(w2, dtype=np.float64)
    if (
        ids.ndim != 3
        or ids.shape[0] != 2
        or not ids.size
        or ids.shape[2] % 2
        or positions.ndim != 4
        or not positions.size
        or batch_size < 1
        or positions.shape != (ids.shape[1], positions.shape[1], 2, ids.shape[2] // 2)
        or (w2 is not None and w2.shape != (*positions.shape[:2], 1))
    ):
        raise ValueError("Expected matched Y, reference draws and W2 scores")
    pool = np.concatenate(pools)
    n = ids.shape[2]
    result = {"mean_l2": np.empty((*positions.shape[:2], 1), dtype=np.float64)}
    if w2 is not None:
        result["centered_w2"] = np.empty_like(w2)
    gram = None
    with threadpool_limits(limits=1, user_api="blas"):
        # Bound the Gram table by the memory of one full expression batch.
        if (
            len(pool) <= ids.size
            and len(pool) ** 2 <= batch_size * n * expression.shape[1]
        ):
            rows = np.argsort(pool)
            y_indices = rows[np.searchsorted(pool[rows], ids[1])]
            x = np.asarray(expression[pool], dtype=np.float64)
            x -= x[y_indices[0, 0]].copy()
            x -= x.mean(axis=0)
            gram = x @ x.T
            del x

        for r, plan in enumerate(positions):
            y = np.asarray(expression[ids[1, r]], dtype=np.float64)
            draws = plan.astype(np.int64)
            draws[:, 1] += len(pools[0])
            draws = draws.reshape(len(plan), n)
            if gram is not None:
                y_dot = gram[y_indices[r]].mean(axis=0)
                y_norm = y_dot[y_indices[r]].mean()
            for start in range(0, len(plan), batch_size):
                block = slice(start, start + batch_size)
                indices = draws[block]
                if gram is None:
                    # Bound memory independently of pool size.
                    delta = np.stack(
                        [(expression[pool[i]] - y).mean(axis=0) for i in indices]
                    )
                    shift2 = np.einsum("ij,ij->i", delta, delta)
                else:
                    cc = gram[indices[:, :, None], indices[:, None, :]].mean(
                        axis=(1, 2)
                    )
                    shift2 = cc + y_norm - 2 * y_dot[indices].mean(axis=1)
                    # Near-equal means can lose precision in the Gram subtraction.
                    for j in np.flatnonzero(shift2 <= np.sqrt(np.finfo(float).eps) * (cc + y_norm)):
                        difference = (expression[pool[indices[j]]] - y).mean(axis=0)
                        shift2[j] = difference @ difference
                if not np.isfinite(shift2).all():
                    raise ValueError("Expected finite reference means")
                result["mean_l2"][r, block, 0] = np.sqrt(shift2)
                if w2 is not None:
                    result["centered_w2"][r, block, 0] = _centered_distance(
                        w2[r, block, 0],
                        shift2,
                        lambda b, idx=indices, target=y: (expression[pool[idx[b]]], target),
                    )
    return result


def reference_centered_w2(expression, pools, ids, positions, w2, batch_size):
    """Center full W2 scores for the stored C and Y draws."""
    return reference_mean_distances(
        expression, pools, ids, positions, batch_size, w2=w2
    )["centered_w2"]
