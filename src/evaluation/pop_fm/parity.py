"""Matched low-order distributions with a controlled higher-order difference.

A stress test on integer arrays, not a perturbation or single-cell simulator.
"""

from itertools import product

import numpy as np


def directions(axes, name, seed):
    if name == "orthogonal":
        v = np.random.default_rng([17601, seed]).standard_normal((len(axes), 3))
        b = np.linalg.qr(axes.astype(float), mode="reduced")[0]
        return np.linalg.qr(v - b @ (b.T @ v), mode="reduced")[0]
    j = {"first": 0, "middle": 8, "late": 32}[name]
    return axes[:, j : j + 3].astype(float)


def pairs(avg, d, seed, count):
    n = len(avg)
    if n < 6 * count or count < 1 or d.shape != (n, 3):
        raise ValueError("Expected three disjoint sets of gene pairs")
    rng = np.random.default_rng([17602, seed])
    result = []
    # Independent random partition, pair within bands of similar expression.
    for j, ids in enumerate(np.array_split(rng.permutation(n), 3)):
        ids = ids[np.argsort(avg[ids], kind="stable")]
        p = []
        for start in range(0, len(ids), 256):
            batch = ids[start : start + 256]
            t = batch[np.argsort(d[batch, j], kind="stable")]
            m = len(t) // 2
            p.append(np.column_stack([t[::-1][:m], t[:m]]))
        z = np.concatenate(p)
        a, b = z.T
        priority = (d[a, j] - d[b, j]) * np.sqrt(0.004 + avg[a] + avg[b])
        result.append(z[np.argsort(-priority, kind="stable")[:count]])
    return np.stack(result)


def make_pair(counts, groups):
    """Four variants per base row in each set. No total or histogram changes."""
    ix = np.asarray(groups)
    if (
        ix.ndim != 3
        or ix.shape[0] != 3
        or ix.shape[2] != 2
        or ix.dtype.kind not in "iu"
        or ix.size < 6
        or np.unique(ix).size != ix.size
        or ix.min() < 0
        or ix.max() >= counts.shape[1]
    ):
        raise ValueError("Expected distinct column pairs")
    signs = np.array(list(product([-1, 1], repeat=3)))
    out = []
    for product_sign in (1, -1):
        s = signs[signs.prod(1) == product_sign]
        a = np.repeat(counts, 4, axis=0)
        for j, cols in enumerate(ix):
            i, k = cols.T
            left, right = a[:, i], a[:, k]
            positive = np.tile(s[:, j], len(counts))[:, None] > 0
            lo, hi = np.minimum(left, right), np.maximum(left, right)
            a[:, i] = np.where(positive, hi, lo)
            a[:, k] = np.where(positive, lo, hi)
        out.append(a)
    return np.stack(out)


def values(points, center, sd):
    x = (points - center) / sd.clip(1e-10)
    return np.stack(
        [
            np.mean(np.prod(x, axis=-1), axis=-1),
            np.mean(np.prod(np.tanh(x), axis=-1), axis=-1),
        ],
        axis=-1,
    )
