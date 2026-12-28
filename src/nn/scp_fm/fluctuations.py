"""Independent-endpoint Gaussian flow matching on population measurement blocks.

In each block, whiten the source then rotate to diagonal target covariance.
The scalar ODE is solved in every coordinate, including low-variance directions.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from src.nn.scp_fm.condition_weights import raw


def rules():
    schemes = {"translate": ("identity", 0.0, 0.0)}
    for name, k in (
        ("scalar", 0.0),
        ("diagonal", 1.0),
        ("half", 0.5),
        ("matrix25", 0.25),
        ("matrix75", 0.75),
    ):
        kind = "matrix" if name.startswith("matrix") else "diagonal"
        for strength in (0.25, 0.5, 1.0):
            schemes[f"{name}_{strength}"] = (kind, k, strength)
    return schemes


def blocks(m):
    c = m.chart
    k = m.field.codec.model.codec.extra.shape[1]
    h = c.main
    end = c.primary.core.width
    if end < h + 32 or end > m.width:
        raise ValueError("Unexpected local fields")
    edges = (0, k, c.start, c.j, c.j + 2, h, h + 32, end, m.width)
    names = (
        "response",
        "genes",
        "location",
        "depth",
        "covariance",
        "histogram",
        "local",
        "composition",
    )
    return {
        k: slice(lo, hi)
        for k, lo, hi in zip(names, edges[:-1], edges[1:], strict=True)
        if hi > lo
    }


def paired(x):
    if x.shape[-2] % 2 or x.shape[-2] < 2:
        raise ValueError("Expected pairs of bootstrap populations")
    return (x[..., ::2, :].astype(float) - x[..., 1::2, :]) / np.sqrt(2.0)


def training_pairs(m, tr, profile):
    """Use only within-condition contrasts. No predicted or empirical center is subtracted."""
    a = raw(m, tr["controls"], tr["hc"], profile["controls"])
    t = raw(m, tr["full"], tr["high"], profile["full"])
    return paired(m.coordinates(a)), paired(m.coordinates(t[:, 1:]))


def integrate(ratio, steps):
    if steps < 1 or not np.all(ratio > 0) or not np.isfinite(ratio).all():
        raise ValueError("Expected positive covariance ratio and step count")

    def velocity(t):
        return (t * ratio - (1.0 - t)) / ((1.0 - t) ** 2 + t * t * ratio)

    y = np.ones_like(ratio, dtype=float)
    path = [y]
    for i in range(steps):
        mid = y * (1 + velocity(i / steps) / (2 * steps))
        y = y + mid * velocity((i + 0.5) / steps) / steps
        path.append(y)
    return np.stack(path)


def matrices(x, y, shrink, strength):
    if (
        x.ndim != 2
        or y.ndim != 2
        or x.shape[1] != y.shape[1]
        or not (0 < shrink <= 1 and 0 < strength <= 1)
    ):
        raise ValueError("Expected paired source and target columns")

    def cov(z):
        v = z.T @ z / len(z)
        diag = np.diag(v)
        return shrink * v + np.diag(
            (1.0 - shrink) * diag + 1.0e-4 * diag.mean().clip(1.0e-14)
        )

    a = cov(x)
    b = cov(y)
    return a, (1.0 - strength) * a + strength * b


def generalized(a, b):
    # S = L L'. Row-wise x -> x L^{-T} Q -> y Q' L', Q diagonalizes L^{-1} T L^{-T}.
    l = np.linalg.cholesky(a)
    u = np.linalg.solve(l, b)
    v = np.linalg.solve(l, u.T)
    ratio, q = np.linalg.eigh(0.5 * (v + v.T))
    forward = np.linalg.solve(l.T, q)
    inverse = q.T @ l.T
    return ratio, forward, inverse


@dataclass(frozen=True)
class Block:
    ratio: np.ndarray
    forward: np.ndarray | None = None
    inverse: np.ndarray | None = None
    unchanged: bool = False

    def __post_init__(self):
        n = len(self.ratio)
        if (
            not n
            or self.ratio.shape != (n,)
            or not np.all(np.isfinite(self.ratio) & (self.ratio > 0))
            or ((self.forward is None) != (self.inverse is None))
        ):
            raise ValueError("Invalid covariance ratio")
        if self.forward is not None:
            if not all(
                u.shape == (n, n) and np.isfinite(u).all()
                for u in [self.forward, self.inverse]
            ):
                raise ValueError("Invalid coordinate basis")

    @classmethod
    def fit(cls, x, y, key):
        kind, k, strength = rules()[key]
        if (
            x.ndim != 2
            or y.ndim != 2
            or x.shape[-1] != y.shape[-1]
            or min(len(x), len(y)) < 2
            or not all(np.isfinite(s).all() for s in [x, y])
        ):
            raise ValueError("Expected at least two observations for both endpoints")
        if kind == "identity":
            return cls(np.ones(x.shape[1]), unchanged=True)
        if kind == "matrix" and x.shape[1] <= 512:
            return cls(*generalized(*matrices(x, y, k, strength)))
        if kind == "matrix":
            k = 1.0
        a = (x * x).mean(0)
        b = (y * y).mean(0)
        guard = a.mean().clip(1.0e-14) * 1.0e-4
        total = (b.mean() + guard) / (a.mean() + guard)
        ratio = (b + guard) / (a + guard)
        # Use a bounded ratio only for poorly identified scalar extrapolations.
        r = k * ratio + (1.0 - k) * total
        return cls((1.0 - strength) + strength * r.clip(0.05, 20.0))

    def scale(self, steps, exact=False):
        if self.unchanged:
            return np.ones((steps + 1, len(self.ratio)))
        if exact:
            t = np.linspace(0.0, 1.0, steps + 1)[:, None]
            return np.sqrt((1.0 - t) ** 2 + t * t * self.ratio)
        return integrate(self.ratio, steps)

    @cached_property
    def end(self):
        return self.scale(16)[-1]

    def at(self, x, scale):
        if x.shape[-1] != len(self.ratio):
            raise ValueError("Wrong block size")
        if self.forward is None:
            return x * scale
        return ((x @ self.forward) * scale) @ self.inverse

    def apply(self, x):
        return self.at(x, self.end)

    def path(self, x, steps=16, exact=False):
        if x.ndim != 1:
            raise ValueError("Expected one source")
        return self.at(x, self.scale(steps, exact))
