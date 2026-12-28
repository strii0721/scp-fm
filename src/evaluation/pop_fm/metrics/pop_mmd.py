"""Signed two-sample MMD squared in the complete log-normalized gene space."""

import numpy as np
from threadpoolctl import threadpool_limits

from src.evaluation.pop_fm.metrics.pop_w2 import _squared_distances
from src.utils.io import atomic_json_save


def _positive(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected positive finite MMD bandwidths or scales")
    return values


def fit_bandwidths(expression, train, *, seed, scales):
    """Pair training rows once, independently of model seed and evaluation samples."""
    if not len(train):
        raise ValueError("MMD requires training cells")
    rows = np.sort(np.concatenate(train))
    if (
        rows.ndim != 1
        or len(rows) < 2
        or rows.dtype.kind not in "iu"
        or rows[0] < 0
        or rows[-1] >= len(expression)
        or np.any(rows[1:] == rows[:-1])
    ):
        raise ValueError("Expected distinct training cell indices")
    np.random.default_rng(seed).shuffle(rows)
    pairs = rows[: 2 * (len(rows) // 2)].reshape(-1, 2)
    distances = np.empty(len(pairs))
    # Bound the working set for memory-mapped training matrices.
    for begin in range(0, len(pairs), 256):
        section = slice(begin, begin + 256)
        a, b = pairs[section].T
        diff = np.subtract(expression[a], expression[b], dtype=np.float64)
        distances[section] = np.linalg.norm(diff, axis=1)
    return _positive(np.median(distances) * _positive(scales))


def prepare_bandwidths(data, cfg, dest):
    """Store the train-only kernel parameters for every line of the current fold."""
    ev = cfg["evaluation"]
    result = {}
    for i, line in enumerate(data.lines):
        seed = [ev["seed"], data.case_index, i]
        widths = fit_bandwidths(line.x, line.train, seed=seed, scales=ev["mmd_scales"])
        line.mmd_bandwidths = widths
        result[line.name] = {
            "seed": seed,
            "pairs": sum(map(len, line.train)) // 2,
            "bandwidths": widths.tolist(),
        }
    atomic_json_save(result, dest / "mmd_bandwidths.json")


def get_bandwidths(stats):
    if stats is None or "mmd_bandwidths" not in stats:
        raise ValueError("Missing training-derived mmd_bandwidths")
    return _positive(stats["mmd_bandwidths"])


def _kernel(x, y, widths):
    cost = _squared_distances(x, y)
    result = np.zeros_like(cost)
    for sigma in widths:
        result += np.exp(cost * (-0.5 / sigma**2))
    return result / len(widths)


def _within(kernel):
    n = kernel.shape[-1]
    return (kernel.sum(axis=(-2, -1)) - np.trace(kernel, axis1=-2, axis2=-1)) / (n * (n - 1))


def mmd2(u, v, bandwidths):
    """U-statistic per draw. Exclude only the two within-sample diagonals."""
    u, v = np.asarray(u), np.asarray(v)
    widths = _positive(bandwidths)
    if u.ndim != 3 or u.shape != v.shape or not u.size or u.shape[1] < 2:
        raise ValueError("Expected matched [round, cell, gene] populations with at least two cells")
    out = np.empty(len(u))
    with threadpool_limits(limits=1, user_api="blas"):
        for r, (a, b) in enumerate(zip(u, v, strict=True)):
            out[r] = (
                _within(_kernel(a, a, widths))
                + _within(_kernel(b, b, widths))
                - 2 * _kernel(a, b, widths).mean()
            )
    return out


def reference_mmd2(expression, pools, ids, positions, bandwidths, batch_size):
    """Evaluate the exact C-to-Y statistic from the shared real-cell kernel table."""
    widths = _positive(bandwidths)
    if (
        ids.ndim != 3
        or ids.shape[0] != 2
        or not ids.size
        or ids.shape[-1] % 2
        or positions.ndim != 4
        or not positions.size
        or len(pools) != 2
        or batch_size < 1
        or positions.shape != (ids.shape[1], positions.shape[1], 2, ids.shape[-1] // 2)
    ):
        raise ValueError("Expected paired C and Y draws of the same size")
    pool = np.concatenate(pools)
    out = np.empty((*positions.shape[:2], 1))
    # Small pools recur in thousands of draws. For large pools use only cells
    # in the current block so the lookup matrix stays bounded.
    capacity = max(4096, 2 * ids.shape[2])
    with threadpool_limits(limits=1, user_api="blas"):
        table = None
        if len(pool) <= capacity:
            cells = np.asarray(expression[pool], dtype=np.float64)
            table = _kernel(cells, cells, widths)
            lookup = np.argsort(pool)
            targets = lookup[np.searchsorted(pool[lookup], ids[1])]
        else:
            batch_size = min(batch_size, capacity // ids.shape[2] - 1)
        for r, plan in enumerate(positions):
            draws = plan.astype(np.int64)
            draws[:, 1] += len(pools[0])
            draws = draws.reshape(len(plan), -1)
            if table is not None:
                y = targets[r]
                yy = _within(table[np.ix_(y, y)])
                cross = table[y].mean(axis=0)
            for start in range(0, len(plan), batch_size):
                part = slice(start, start + batch_size)
                c = draws[part]
                kernel = table
                if kernel is None:
                    rows, inverse = np.unique(pool[c], return_inverse=True)
                    cells = np.asarray(expression[rows], dtype=np.float64)
                    target = expression[ids[1, r]]
                    kernel = _kernel(cells, cells, widths)
                    yy = _within(_kernel(target, target, widths))
                    cross = _kernel(target, cells, widths).mean(axis=0)
                    c = inverse.reshape(c.shape)
                cc = _within(kernel[c[:, :, None], c[:, None, :]])
                out[r, part, 0] = cc + yy - 2 * cross[c].mean(axis=1)
    return out
