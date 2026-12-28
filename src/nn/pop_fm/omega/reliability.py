"""Reliability of marginal innovations across training conditions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reliability:
    center: np.ndarray
    ratio: np.ndarray

    def __post_init__(self):
        if (
            self.center.ndim != 1
            or self.ratio.shape != self.center.shape
            or not len(self.center)
            or not np.isfinite(self.center).all()
            or not np.all((self.ratio >= 0) & (self.ratio <= 1))
        ):
            raise ValueError("Invalid marginal reliability estimate")

    @classmethod
    def fit(cls, values):
        # Each condition supplies one full pool, then draws from that pool.
        if (
            values.ndim != 3
            or values.shape[0] < 3
            or values.shape[1] < 3
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected full pools with separate replicate draws")
        t = values[:, 0].astype(float)
        noise = ((values[:, 1:] - t[:, None]) ** 2).mean(1)
        center = np.median(t, axis=0)

        def robust(x):
            return np.minimum(x, np.quantile(x, 0.95, axis=0)).mean(0)

        u = robust((t - center) ** 2)
        v = robust(noise)
        return cls(center, u / (u + v).clip(1.0e-10))

    def blend(self, x, style, level):
        if (
            not 0 <= level <= 1
            or x.shape[-1] != len(self.center)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid mixture request")
        if style == "fixed":
            return x * level
        if style == "shared":
            return np.broadcast_to(self.center, x.shape).copy()
        if style == "adaptive":
            return self.center + (x - self.center) * (
                self.ratio + level * (1.0 - self.ratio)
            )
        raise ValueError("Unknown mixture")

    def prefix(self, n):
        if not 0 < n <= len(self.ratio):
            raise ValueError("Invalid marginal budget")
        return Reliability(self.center[:n], self.ratio[:n])

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))


def innovations(b, train, op):
    raw = train["full"]
    table = []
    for j in (0, 5, 6, 7, 8):
        x = raw[:, j]
        u = b.lift(b.take(x))
        table.append(op.take(x).astype(float) - op.take(u))
    return np.stack(table, 1)
