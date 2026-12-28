"""Paired independent-sample tests of shape retained beyond location."""

import numpy as np


def residual_axes(x, columns, rank=32, seed=20300):
    """Randomized PCA in the orthogonal complement of fixed fitted axes."""
    n, g = x.shape
    if (
        columns.ndim != 2
        or columns.shape[0] != g
        or rank < 1
        or rank + max(columns.shape[1], 16) >= min(n, g)
    ):
        raise ValueError("Need sufficient independent rows and columns")
    q = np.linalg.qr(columns.astype(float), mode="reduced")[0]
    a = x.astype(float) - x.mean(0, dtype=float)
    a -= (a @ q) @ q.T
    rng = np.random.default_rng(seed)
    y = a @ rng.normal(size=(g, rank + 16))
    for _ in range(2):
        r = np.linalg.qr(y, mode="reduced")[0]
        y = a @ (a.T @ r)
    small = np.linalg.qr(y, mode="reduced")[0].T @ a
    w = np.linalg.svd(small, full_matrices=False)[2][:rank].T
    np.testing.assert_allclose(w.T @ q, 0.0, atol=1e-7)
    np.testing.assert_allclose(w.T @ w, np.eye(rank), atol=1e-7)
    return w


def projected(u, name):
    if u.ndim != 2 or len(u) < 2 or u.shape[1] < 2:
        raise ValueError("Expected a population with at least two dimensions")
    s = u.astype(float) - u.mean(0, dtype=float)
    diag = s.std(0, dtype=float, ddof=1)
    v = s.T @ s / (len(u) - 1)
    return {
        f"{name}_variance": diag**2,
        f"{name}_cov": v[np.triu_indices(len(v), 1)],
        f"{name}_shape": np.sort(s / diag.clip(1e-8), axis=0).ravel(),
    }


def moments(z):
    """Return condition rows for each decoder. All dot products use column-centering across conditions."""
    if z.ndim != 3 or min(z.shape[:2]) < 3 or not np.isfinite(z).all():
        raise ValueError(
            "Expected conditions by (two references and estimators) by features"
        )
    a, b, p = z[:, 0:1].astype(float), z[:, 1:2].astype(float), z[:, 2:].astype(float)
    center = lambda v: v - v.mean(0, keepdims=True)
    dot = lambda v, w: (v * w).mean(-1)
    x, y, r = map(center, (a, b, p))
    return np.stack(
        np.broadcast_arrays(
            dot(p - a, p - a),
            dot(p - b, p - b),
            dot(a - b, a - b),
            dot(x, x),
            dot(y, y),
            dot(x, y),
            dot(r, x),
            dot(r, y),
            dot(r, r),
        ),
        -1,
    )


def variants(m, y, donor):
    if y.shape != donor.shape or y.shape != (m.width,):
        raise ValueError("Expected two matching population endpoints")
    c = m.chart
    j = c.j + 1
    k = c.main
    w = c.core.width
    assert j < k < k + 32 < w < m.width
    common = m.field.mean

    def set_to(x, start, end, reference):
        p = x.copy()
        p[start:end] = reference[start:end]
        np.testing.assert_array_equal(p[:j], y[:j])
        return p

    fixed = set_to(y, j, m.width, common)
    return {
        "fixed": fixed,
        "cov_only": set_to(fixed, j, k, y),
        "full": y,
        "no_cov": set_to(y, j, k, common),
        "no_depth": set_to(y, k, k + 32, common),
        "no_local": set_to(y, k + 32, w, common),
        "no_composition": set_to(y, w, m.width, common),
        "other": set_to(y, j, m.width, donor),
    }
