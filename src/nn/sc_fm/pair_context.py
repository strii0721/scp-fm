"""Pairwise descriptors from the training control count matrix only."""

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad

fields = (
    "correlation",
    "detection",
    "residual",
    "local",
    "asym_query",
    "asym_output",
    "common_axes",
)


def standardized(x):
    q = x.astype(np.float32, copy=True)
    q -= q.mean(0, dtype=float).astype("f")
    q /= np.sqrt(np.einsum("ij,ij->j", q, q, dtype=float)).clip(1e-5).astype("f")
    return q


def orthonormal(x, tolerance=1e-6):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > max(tolerance, s.max() * tolerance)]


def residualize(y, q):
    if len(q) != len(y):
        raise ValueError("Mismatched controls")
    return y - q @ (q.T @ y)


def control_axes(y, seed, k=16):
    r = np.random.default_rng(seed)
    u = orthonormal(y @ r.standard_normal((y.shape[1], k + 16), dtype="f"))
    for _ in range(3):
        u = orthonormal(y @ orthonormal(y.T @ u))
    b = u.T @ y
    v = np.linalg.eigh(b @ b.T)[1][:, ::-1]
    return u @ v[:, :k]


def describe(control, query, seed, chunk=1024, verify=False):
    if (
        len(control) < 64
        or query.ndim != 1
        or not len(query)
        or query.dtype.kind not in "iu"
        or query.min() < 0
        or query.max() >= control.shape[1]
    ):
        raise ValueError("Invalid control or gene query")
    x = expression(pad(control))
    a = np.log(control.sum(1, dtype=float))
    b = np.log(np.count_nonzero(control, axis=1))
    d = standardized(np.column_stack([a, b]))
    u, v = d.T * np.sqrt(len(x))
    depth = orthonormal(standardized(np.stack((u, v, u * u, u * v, v * v), 1)))
    n = len(x)
    ref = standardized(x[:, query])
    det = standardized(x[:, query] > 0)
    res = standardized(residualize(ref, depth))
    sq = standardized(np.clip(res * np.sqrt(n), -6, 6) ** 2)
    # Estimate shared axes after removing broad nuisance variation.
    centered = np.empty_like(x)
    for i in range(0, x.shape[1], chunk):
        s = slice(i, i + chunk)
        centered[:, s] = residualize(
            x[:, s] - x[:, s].mean(0, dtype=float).astype("f"), depth
        )
    q = control_axes(centered, seed)
    del centered
    qp = q.T @ res
    local = standardized(residualize(res, q))
    out = np.empty((len(query), x.shape[1], len(fields)), "f")
    for i in range(0, x.shape[1], chunk):
        s = slice(i, i + chunk)
        y = standardized(x[:, s])
        freq = standardized(x[:, s] > 0)
        r = standardized(residualize(y, depth))
        p = q.T @ r
        delta = standardized(r - q @ p)
        high = standardized(np.clip(r * np.sqrt(n), -6, 6) ** 2)
        out[:, s] = np.stack(
            (
                ref.T @ y,
                det.T @ freq,
                res.T @ r,
                local.T @ delta,
                sq.T @ r,
                res.T @ high,
                qp.T @ p,
            ),
            -1,
        )
    width = ref.shape[1]
    sd = x.std(0, dtype=float)
    if verify:
        # Recompute a subset as stand-alone, reverse-order queries without
        # changing any statistic that is fitted on the source controls.
        sample = np.arange(min(7, width))[::-1]
        columns = np.arange(0, x.shape[1], max(1, x.shape[1] // 67))
        loc = np.r_[query[sample], columns]
        raw = standardized(x[:, loc])
        f = standardized(x[:, loc] > 0)
        h = standardized(residualize(raw, depth))
        z = standardized(residualize(h, q))
        t = standardized(np.clip(h * np.sqrt(n), -6, 6) ** 2)
        w = q.T @ h
        expected = np.stack(
            (raw.T @ raw, f.T @ f, h.T @ h, z.T @ z, t.T @ h, h.T @ t, w.T @ w), -1
        )
        np.testing.assert_allclose(
            out[sample][:, columns], expected[: len(sample), len(sample) :], atol=1e-4
        )
    if not np.isfinite(out).all() or abs(out).max() > 1.001:
        raise ArithmeticError("Invalid control feature")
    out[np.arange(width), query] = 0
    return out, np.stack([x.mean(0, dtype=float), sd, (x > 0).mean(0)], -1)


def split(control, indices, seed=22100, verify=False):
    order = np.random.default_rng(seed).permutation(len(control))
    for i, rows in enumerate(np.array_split(order, 2)):
        corr, stats = describe(control[rows], indices, seed + i + 1, verify=verify)
        yield rows, corr, stats
