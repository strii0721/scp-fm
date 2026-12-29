"""Allocate additional shared mean measurements in a block operator's null space."""

from dataclasses import replace

import numpy as np

from src.nn.pop_fm.beta.compact.row_space import RowSpace
from src.nn.pop_fm.beta.sparse.adaptive import response_axes

# Initial response rank, number of new axes, source of the axes.
designs = {
    "base": (16, 0, "standard"),
    "standard48": (48, 0, "standard"),
    "signal16": (0, 16, "signal"),
    "signal48": (0, 48, "signal"),
    "pool16": (0, 16, "pool"),
    "pool48": (0, 48, "pool"),
    "plus32": (16, 32, "pool"),
    "plus96": (16, 96, "pool"),
    "plus192": (16, 192, "pool"),
}


def axes(x, k):
    """Leading empirical second-moment directions, restricted to the data span."""
    if x.ndim != 2 or not 0 < k < min(x.shape):
        raise ValueError("Incompatible sample count and basis rank")
    v, q = np.linalg.eigh(x @ x.T)
    if v[-k] < max(1e-12, v[-1] * 1e-12):
        raise ValueError("Insufficient residual rank")
    u = x.T @ q[:, ::-1][:, :k]
    return np.linalg.qr(u, mode="reduced")[0]


def fit_basis(codec, raw, idx, control, config, initial=None):
    start, rank, method = designs[config]
    b = codec
    n = len(b.avg)
    if raw.shape[1] < 5 or len(raw) != len(idx):
        raise ValueError("Need each condition's center and four measured resamples")
    center = raw[:, 0, :n].astype(float)
    if initial is None:
        initial = response_axes(b, b.avg, center, idx, count=start)
    if initial.shape != (n, start):
        raise ValueError("Unexpected initial rank")
    cur = replace(b, extra=initial)
    if method == "standard":
        return cur
    space = RowSpace(cur)
    center[np.arange(len(idx)), idx] = b.avg[idx]
    center -= b.avg
    if method == "pool":
        real = raw[:, 1:5, :n].astype(float)
        real[np.arange(len(idx)), :, idx] = b.avg[idx][..., None]
        within = (real - real.mean(1, keepdims=True)).reshape(-1, n)
        ref = control[:256, :n].astype(float) - b.avg
        # Three equal sources before projection, with no query or name at inference.
        center = np.vstack(
            (
                center,
                within * np.sqrt(len(center) / len(within)),
                ref * np.sqrt(len(center) / len(ref)),
            )
        )
    residual = center - space.project(center)
    q = axes(residual, rank)
    if np.max(abs(space.project(q.T))) > 1.0e-6:
        raise ArithmeticError("Non-orthogonal new axes")
    result = replace(cur, extra=np.column_stack([initial, q]))
    if result.n_mean != b.n_mean - b.extra.shape[1] + start + rank:
        raise ValueError("Residual dimension allocation is wrong")
    return result


def losses(space, arrays):
    """Frobenius loss of an orthogonal projection on paired contrasts."""
    return np.stack([np.square(x - space.project(x)).sum(-1) for x in arrays], axis=-1)


def contrasts(b, raw, idx, shared):
    n = len(b.avg)
    if len(shared) != n or len(raw) != len(idx):
        raise ValueError("Mismatched condition means")
    x = raw[:, 0, :n].astype(float)
    a = x - b.avg
    direct = np.zeros_like(x)
    rows = np.arange(len(x)), idx
    direct[rows] = a[rows]
    off = x - shared
    off[rows] = 0
    t = raw[:, 1:5, :n].astype(float)
    delta = (t[:, 0::2] - t[:, 1::2]) / np.sqrt(2.0)
    return [a, off, direct, delta[:, 0], delta[:, 1]]


def shared_mean(b, raw, idx):
    center = raw[:, 0, : len(b.avg)].astype(float)
    center[np.arange(len(idx)), idx] = b.avg[idx]
    return center.mean(0)
