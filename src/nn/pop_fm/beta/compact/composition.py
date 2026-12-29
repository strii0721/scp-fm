"""Low dimensional, additive distributions of single-cell composition.

The histograms contain no gene or target identifiers. Column means and the
projected joint statistics preserve the information tied to specific genes.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from src.nn.pop_fm.beta.coordinates import probabilities
from src.nn.pop_fm.beta.histograms import histogram

names = (
    "detected",
    "log_mean",
    "energy",
    "soft",
    "wave3",
    "wave9",
    "weighted",
    "fourth",
)
groups = {
    "composition": (0, 1, 2, 3),
    "waves": (0, 1, 4, 5),
    "energy": (2, 3, 6, 7),
    "mixed": (0, 2, 3, 6),
}
grid = np.linspace(-4.0, 4.0, 33)


def pointwise(x, center, weight, i):
    if i == 0:
        return x != 0
    if i == 1:
        return x
    if i == 2:
        return (x - center) ** 2
    if i == 3:
        q = x * x
        return q / (q + 0.25)
    if i == 4:
        return 1.0 - np.cos(3 * x)
    if i == 5:
        return 1.0 - np.cos(9 * x)
    if i == 6:
        return (x - center) ** 2 * weight
    if i == 7:
        return x**4
    raise ValueError("Unknown composition function")


@dataclass(frozen=True)
class Composition:
    center: np.ndarray
    offset: np.ndarray
    scale: np.ndarray
    indices: tuple

    @property
    def width(self):
        return len(self.indices) * 32

    @cached_property
    def weight(self):
        return 1.0 / (0.01 + self.center)

    def values(self, x):
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != len(self.center)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected finite expression in the fitted gene order")
        return np.column_stack(
            [
                pointwise(x, self.center, self.weight, i).mean(1, dtype=float)
                for i in self.indices
            ]
        )

    @classmethod
    def fit(cls, x, center, indices=groups["composition"]):
        if (
            center.ndim != 1
            or np.any(center < 0)
            or not np.isfinite(center).all()
            or len(set(indices)) != len(indices)
            or not len(indices)
        ):
            raise ValueError("Expected non-negative center and unique channels")
        tmp = cls(center, None, None, tuple(indices))
        vals = np.concatenate(
            [tmp.values(x[i : i + 256]) for i in range(0, len(x), 256)]
        )
        return cls(center, vals.mean(0), vals.std(0).clip(1e-6), tuple(indices))

    def profile(self, v):
        if (
            v.ndim != 2
            or not len(v)
            or v.shape[1] != len(self.indices)
            or not np.isfinite(v).all()
        ):
            raise ValueError("Invalid cell statistics")
        return histogram(np.arcsinh((v - self.offset) / self.scale), grid)

    def encode(self, x):
        return self.profile(self.values(x))

    def quantiles(self, z, n):
        if z.shape != (self.width,) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("Unexpected histogram or requested cell count")
        p = probabilities(z)
        t = (np.arange(n) + 0.5) / n
        cols = []
        for u in p:
            used = u > 1.0e-8
            values = np.interp(t, np.cumsum(u[used]) - 0.5 * u[used], grid[used])
            cols.append(values)
        return np.sinh(np.column_stack(cols)) * self.scale + self.offset

    def save(self, path):
        np.savez(
            path,
            center=self.center,
            offset=self.offset,
            scale=self.scale,
            indices=self.indices,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            obj = cls(
                d["center"], d["offset"], d["scale"], tuple(d["indices"].tolist())
            )
        if (
            not obj.width
            or len(set(obj.indices)) != len(obj.indices)
            or min(obj.indices) < 0
            or max(obj.indices) >= len(names)
            or obj.center.ndim != 1
            or (obj.center < 0).any()
            or obj.offset.shape != obj.scale.shape
            or obj.scale.shape != (len(obj.indices),)
            or not np.isfinite(np.r_[obj.center, obj.offset, obj.scale]).all()
            or np.any(obj.scale <= 0)
        ):
            raise ValueError("Invalid saved population profiles")
        return obj
