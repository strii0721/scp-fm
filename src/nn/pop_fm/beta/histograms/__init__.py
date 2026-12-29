"""Additive piecewise-linear histograms of standardized cell-state factors."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.copula import ConditionalDecoder


def features(counts, axes):
    n, g = counts.shape
    if counts.dtype.kind not in "iu" or counts.min() < 0 or axes.shape[0] != g:
        raise ValueError("Count matrix on the training panel required")
    total = counts.sum(1, dtype=float)
    if not np.all(total > 0):
        raise ValueError("Empty library")
    proj = np.zeros((n, axes.shape[1]))
    for j in range(0, g, 256):
        sl = slice(j, j + 256)
        x = np.log1p(counts[:, sl] * (10000 / total[:, None]))
        proj += x @ axes[sl]
    return np.column_stack((np.log(total), (counts > 0).mean(1), proj))


def histogram(x, grid):
    step = grid[1] - grid[0]
    r = ((x - grid[0]) / step).clip(0, len(grid) - 1)
    i = np.minimum(r.astype(int), len(grid) - 2)
    f = r - i
    counts = np.zeros((x.shape[1], len(grid)))
    j = np.arange(len(counts))[None, :]
    np.add.at(counts, (j, i), 1 - f)
    np.add.at(counts, (j, i + 1), f)
    return (counts[:, :-1].ravel() / len(x)).astype("f")


def probabilities(z, n):
    if z.ndim != 1 or z.size % (n - 1) or not np.isfinite(z).all():
        raise ValueError("Invalid histogram")
    a = z.reshape(-1, n - 1).astype(float)
    p = np.column_stack((a, 1 - a.sum(1))).clip(0)
    return p / p.sum(1, keepdims=True)


def quantile_map(h, p, grid):
    n = len(h)
    points = (np.arange(n) + 0.5) / n
    out = h.copy()
    for j, a in enumerate(p):
        cdf = np.cumsum(a)
        idx = np.searchsorted(cdf, points).clip(0, len(grid) - 1)
        x = grid[idx]
        if x.std() > 1e-8:
            out[h[:, j].argsort(), j] = (x - x.mean()) / x.std()
    return out


@dataclass
class Histograms:
    axes: np.ndarray
    center: np.ndarray
    operator: np.ndarray
    grid: np.ndarray

    @classmethod
    def fit(cls, training, basis, hurdle, d=8):
        if d < 2 or d > hurdle.factors.shape[1] or len(training) != len(hurdle.factors):
            raise ValueError("The training set must match the fitted factor pool")
        axes = basis.axes[:, : d - 2]
        f = features(training, axes)
        center = f.mean(0)
        op = np.linalg.lstsq(f - center, hurdle.factors[:, :d], rcond=1e-9)[0]
        np.testing.assert_allclose((f - center) @ op, hurdle.factors[:, :d], atol=2e-5)
        return cls(axes, center, op, np.linspace(-4, 4, 33))

    @property
    def width(self):
        return (len(self.grid) - 1) * len(self.center)

    def encode(self, counts):
        x = (features(counts, self.axes) - self.center) @ self.operator
        return histogram(x, self.grid)

    def decoder(self, hurdle, basis, z, n, seed, axes=None):
        if z.shape != (self.width,):
            raise ValueError("Unexpected histogram length")
        p = probabilities(z, len(self.grid))[:axes]

        def condition(h):
            return quantile_map(h, p, self.grid)

        return ConditionalDecoder(
            basis, hurdle.draw(n, seed, transform=condition), seed
        )

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))
