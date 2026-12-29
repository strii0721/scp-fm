"""Recover conditional correlations under varying response amplitudes.

Only group means and the graph's observed second moments are used. The
diagonal and head block stay fixed. No intervention identity is needed.
"""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.compact import sqrt_pair
from src.nn.pop_fm.beta.sparse.covariance import tr


def diag(c):
    return np.diagonal(c, axis1=-2, axis2=-1)


def schur(c, k=8):
    """Observed head covariance, loadings and diagonal residual scales."""
    a = c[..., :k, :k]
    h = c[..., k:, :k] @ sqrt_pair(a)[1]
    s = np.sqrt((diag(c)[..., k:] - (h * h).sum(-1)).clip(0))
    return a, h, s


def completion(c, corr, loading):
    """Complete each missing conditional correlation via a shared factor."""
    a, h, s = schur(c, c.shape[-1] - len(corr))
    if (
        loading.shape != s.shape
        or not np.isfinite(loading).all()
        or np.max(abs(loading)) > 1
    ):
        raise ValueError("Invalid conditional loading")
    t = np.sqrt((1 - loading**2).clip(0)) * s
    r = loading * s
    k = a.shape[-1]
    out = c.astype(float, copy=True)
    out[..., k:, k:] = (
        h @ tr(h)
        + corr * t[..., :, None] * t[..., None, :]
        + r[..., :, None] * r[..., None, :]
    )
    return out


@dataclass(frozen=True)
class Dispersion:
    mean: np.ndarray
    noise: np.ndarray
    scale: np.ndarray
    corr: np.ndarray

    @property
    def k(self):
        return len(self.mean) - len(self.scale)

    @classmethod
    def fit(cls, means, cov, corr):
        k = means.shape[-1] - len(corr)
        if (
            means.ndim != 2
            or len(means) < 2
            or cov.shape != (*means.shape, means.shape[-1])
            or k < 1
        ):
            raise ValueError("Invalid training groups")
        sd = schur(cov, k)[2]
        return cls(
            means.mean(0),
            means.std(0).clip(1e-6),
            np.sqrt((sd**2).mean(0)).clip(1e-6),
            corr.copy(),
        )

    def shifts(self, mean, c):
        k = self.k
        if mean.shape != c.shape[:-1] or mean.shape[-1] != len(self.mean):
            raise ValueError("Wrong projected moments")
        d = mean - self.mean
        a, h, s = schur(c, k)
        v = d[..., k:]
        adjust = (h @ sqrt_pair(a)[1] @ d[..., :k, None])[..., 0]
        return v, v - adjust, s

    def loadings(self, mean, c, key):
        v, w, s = self.shifts(mean, c)
        if key == "shared":
            return np.zeros_like(s)
        method, correction, factor = key.split("_")
        if correction not in ("raw", "cond") or not 0 <= float(factor) <= 8:
            raise ValueError("Invalid alignment rule")
        d = v if correction == "raw" else w
        z = abs(d) / self.noise[self.k :]
        gate = (z * z) / (z * z + 4)
        if method == "diagonal":
            r = np.sign(d) * np.sqrt((s * s - self.scale**2).clip(0)) * gate
        elif method == "fit":
            x = (d / self.scale) ** 2
            a = (
                (x * ((s / self.scale) ** 2 - 1)).sum(-1, keepdims=True)
                / (x * x).sum(-1, keepdims=True).clip(0.02)
            ).clip(0, 4)
            r = d * gate * np.sqrt(a)
        elif method == "fixed":
            r = d * gate
        else:
            raise ValueError("Unknown alignment rule")
        return (r * np.sqrt(float(factor)) / s.clip(1e-8)).clip(-0.999, 0.999)

    def restore(self, mean, c, key):
        return completion(c, self.corr, self.loadings(mean, c, key))
