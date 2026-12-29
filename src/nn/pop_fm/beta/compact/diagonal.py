"""Fit shared axes on which conditional covariance changes are nearly diagonal."""

import numpy as np

from src.nn.pop_fm.beta.compact import Graph, sqrt_pair
from src.nn.pop_fm.beta.sparse.covariance import rotation, to_corr, tr


def schedule(n):
    """Round-robin sweep of disjoint column pairs."""
    idx = np.arange(n + n % 2)
    for _ in range(len(idx) - 1):
        a, b = idx.reshape(2, -1)
        b = b[::-1]
        ix = (a < n) & (b < n)
        yield a[ix], b[ix]
        idx[1:] = np.roll(idx[1:], 1)


def jacobi(x, steps=8):
    """Maximize the total squared diagonal by pairwise rotations."""
    if (
        x.ndim != 3
        or x.shape[1] != x.shape[2]
        or x.shape[1] < 2
        or len(x) < 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a batch of finite symmetric matrices")
    n = x.shape[-1]
    u = np.eye(n)
    v = x.astype(float, copy=True)

    def energy():
        return (np.diagonal(v, axis1=-2, axis2=-1) ** 2).sum()

    profile = [energy()]
    for _ in range(steps):
        for a, b in schedule(n):
            d = v[:, a, a] - v[:, b, b]
            e = 2 * v[:, a, b]
            angle = 0.25 * np.arctan2(2 * (d * e).sum(0), ((d - e) * (d + e)).sum(0))
            co, si = np.cos(angle), np.sin(angle)
            for mat in (u, v, tr(v)):
                l = mat[..., a]
                r = mat[..., b]
                mat[..., a] = l * co + r * si
                mat[..., b] = r * co - l * si
        profile.append(energy())
        if profile[-1] - profile[-2] < 1e-7 * max(profile[-1], 1e-12):
            break
    return u, np.asarray(profile)


def residual(v, k):
    b = v[..., k:, :k] @ sqrt_pair(v[..., :k, :k])[1]
    return v[..., k:, k:] - b @ tr(b)


def axes(v, style):
    """Input is ordered as depth then PC scores, pooled within conditions."""
    tail = residual(v, 8)
    d = tail - tail.mean(0)
    if style == "ordered":
        return np.eye(tail.shape[-1])
    if style == "robust":
        a = np.linalg.norm(d, axis=(1, 2))
        d = d / (a / np.median(a).clip(1e-8)).clip(1.0)[:, None, None]
    if style == "energy":
        return np.linalg.eigh((d @ tr(d)).mean(0))[1][:, ::-1]
    if style not in ("joint", "robust"):
        raise ValueError("Unknown shared conditional axis rule")
    u, y = jacobi(d)
    if np.diff(y).min() < -1e-7:
        raise ArithmeticError("Non-monotone joint diagonalization")
    strength = np.diagonal(u.T @ d @ u, axis1=1, axis2=2).var(0)
    return u[:, np.argsort(-strength, kind="stable")]


def fit_graph(v, ld, k, u):
    """v holds training covariances, depth first. Graph acts with depth last."""
    n = v.shape[-1]
    if (
        not 8 <= k < n
        or u.shape != (n - 8, n - 8)
        or not np.allclose(u.T @ u, np.eye(n - 8), atol=1e-7)
    ):
        raise ValueError("Incorrect graph axes or size")
    op = np.eye(n)
    op[8:, 8:] = u
    x = op.T @ v.reshape(-1, n, n) @ op
    s = residual(x, k).mean(0)
    w, z = np.linalg.eigh((s + s.T) / 2)
    corr = to_corr((z * w.clip(1e-6)) @ z.T)
    r = rotation(v.reshape(-1, n, n), "ordered") @ op
    return Graph(r, corr, float(ld), k)
