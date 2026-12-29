"""Retain a covariance block. Complete omitted axes with a training-only linear model."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.projection import BlockCodec


def conditional(S, keep):
    """If the full covariance is S, y=Lx+e with uncorrelated residual e."""
    k = S[np.ix_(keep, keep)]
    loading = np.linalg.solve(k, S[keep]).T
    residual = S - loading @ k @ loading.T
    residual = (residual + residual.T) / 2
    residual[keep, :] = 0
    residual[:, keep] = 0
    loading[keep] = np.eye(len(keep))
    return loading, residual


def covariance(z, q, j, ld):
    v = np.concatenate((q, z[..., j : j + 1] - ld), axis=-1)
    n = v.shape[-1]
    a, b = np.triu_indices(n)
    S = np.empty(z.shape[:-1] + (n, n), dtype=float)
    depth = z[..., j + 1 : j + 2] - 2 * ld * z[..., j : j + 1] + ld * ld
    raw = np.concatenate([z[..., j + 2 :], depth], axis=-1)
    S[..., a, b] = S[..., b, a] = raw
    return S - v[..., None, :] * v[..., :, None]


@dataclass(frozen=True)
class Reduced:
    base: BlockCodec
    axes: int
    loading: np.ndarray
    residual: np.ndarray

    @property
    def width(self):
        return self.base.depth_index + 2 + self.axes * (self.axes + 3) // 2

    @property
    def keep(self):
        return np.r_[np.arange(self.axes, dtype=int), self.base.basis.axes.shape[1]]

    @property
    def selection(self):
        k = self.base.basis.axes.shape[1] + 1
        i, j = np.triu_indices(k)
        sel = np.isin(i, self.keep) & np.isin(j, self.keep)
        start = self.base.depth_index + 2
        return np.r_[np.arange(start), start + np.flatnonzero(sel[:-1])]

    def take(self, full):
        return self.base.take(full)[..., self.selection]

    def encode(self, counts):
        return self.base.encode(counts)[self.selection]

    def block(self, z):
        z = z.astype(float, copy=False)
        u = z[..., self.base.n_mean : self.base.n_mean + self.axes]
        return covariance(z, u, self.base.depth_index, self.base.basis.log_depth)

    def restore(self, z):
        if z.shape[-1] != self.width or not np.isfinite(z).all():
            raise ValueError("Invalid compressed endpoint")
        return self.loading @ self.block(z) @ self.loading.T + self.residual

    def lift(self, z):
        cov = self.restore(z)
        b = self.base
        j = b.depth_index
        depth = z[..., j : j + 2].astype(float)
        m = (b.predict(z[..., b.n_mean : j], depth) + b.residual(z)).clip(0, 9.211)
        full = b.ref.marginal.expand(
            np.concatenate(
                [m, depth, np.zeros(z.shape[:-1] + (b.width - j - 2,))], axis=-1
            )
        ).astype(float)
        g = len(b.avg)
        q = (full[..., :g] - b.basis.center) @ b.basis.axes
        v = np.concatenate([q, depth[..., :1] - b.basis.log_depth], -1)
        raw = cov + v[..., None, :] * v[..., :, None]
        a, d = np.triu_indices(v.shape[-1])
        full[..., 3 * g : 3 * g + 2] = depth
        full[..., 3 * g + 2 :] = raw[..., a[:-1], d[:-1]]
        return full

    @classmethod
    def fit(cls, base, axes, S):
        n = base.basis.axes.shape[1]
        if not 0 <= axes <= n or S.shape != (n + 1, n + 1):
            raise ValueError("Invalid covariance dimensions")
        k = np.r_[np.arange(axes, dtype=int), n]
        return cls(base, axes, *conditional(S, k))

    def save(self, path):
        np.savez(path, axes=self.axes, loading=self.loading, residual=self.residual)

    @classmethod
    def load(cls, path, base):
        with np.load(path, allow_pickle=False) as f:
            return cls(base, int(f["axes"]), f["loading"], f["residual"])
