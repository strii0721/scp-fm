"""Additive spectral features beyond the covariance of projected expression."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Spectrum:
    center: np.ndarray
    scale: np.ndarray
    axes: np.ndarray
    residual: bool

    def __post_init__(self):
        if (
            self.center.ndim != 1
            or self.center.shape != self.scale.shape
            or self.axes.ndim != 2
            or self.axes.shape[0] != len(self.center)
            or not self.axes.shape[1]
            or np.any(self.scale <= 0)
            or not all(
                np.isfinite(v).all() for v in (self.center, self.scale, self.axes)
            )
        ):
            raise ValueError("Unexpected spectral basis")

    @property
    def width(self):
        return self.axes.shape[1] * 2

    @classmethod
    def fit(cls, ref, width=256, mode="global", residual=True, seed=17701):
        x = np.asarray(ref, dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 48
            or len(x) < 64
            or width < 2
            or width % 2
            or mode not in ("global", "first", "bands")
        ):
            raise ValueError("Need 48 training scores and an even feature count")
        rng = np.random.default_rng(seed)
        k = width // 2
        d = rng.normal(size=(k, 48))
        if mode == "first":
            d[:, 16:] = 0.0
        if mode == "bands":
            d[np.arange(48)[None, :] // 8 != np.arange(k)[:, None] % 6] = 0.0
        radius = np.take(
            [0.75, 1.15, 1.65, 2.2], (np.arange(k) + np.arange(k) // 6) % 4
        )
        d *= (radius / np.linalg.norm(d, axis=1))[:, None]
        return cls(
            x.mean(0), x.std(0).clip(1e-4), np.ascontiguousarray(d.T), bool(residual)
        )

    @cached_property
    def coefficients(self):
        v = (self.axes**2).sum(0)
        a = np.exp(-0.5 * v)
        # Remove first and second Gaussian-chaos components before pooling.
        # Means of the raw cosine are also centered for conditioning.
        var_sin = 0.5 * (1 - np.exp(-2 * v))
        var_cos = 0.5 * (1 - np.exp(-v)) ** 2
        b = a if self.residual else np.zeros_like(a)
        p = np.sqrt(np.maximum(var_sin - v * b * b, 1e-4))
        q = np.sqrt(np.maximum(var_cos - 0.5 * (v * b) ** 2, 1e-4))
        return v, a, b, p, q

    def features(self, points):
        t = ((points - self.center) / self.scale) @ self.axes
        v, a, b, p, q = self.coefficients
        return np.concatenate(
            [(np.sin(t) - b * t) / p, (np.cos(t) - a + 0.5 * b * (t * t - v)) / q],
            axis=-1,
        )

    def encode(self, points):
        if (
            points.ndim != 2
            or not len(points)
            or points.shape[1] != len(self.center)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Invalid point cloud")
        return self.features(points).mean(0)

    def loss(self, y, goal):
        """Mean squared feature error / 2, and n times its derivative in raw scores."""
        t = ((y - self.center) / self.scale) @ self.axes
        v, a, b, p, q = self.coefficients
        s, c = np.sin(t), np.cos(t)
        r = (
            np.r_[
                (s.mean(0) - b * t.mean(0)) / p,
                (c.mean(0) - a + 0.5 * b * ((t * t).mean(0) - v)) / q,
            ]
            - goal
        )
        u, w = np.split(r / self.width, 2)
        grad = (c - b) * (u / p) + (-s + b * t) * (w / q)
        return 0.5 * (r @ r) / self.width, (grad @ self.axes.T) / self.scale

    def solve(self, x, depth, encoding, strength=0.5, steps=24, preserve=0):
        """Retain the full joint mean/covariance while moving a decoded cloud.

        Rotations act on the residual after fitting the intercept and the
        known per-cell depth. Optional leading components are fixed for all
        cells. Only the independent residual columns are whitened.
        """
        x = np.asarray(x, float)
        depth = np.asarray(depth, float)
        encoding = np.asarray(encoding, float)
        n = len(x)
        if (
            depth.shape != (n,)
            or x.shape != (n, len(self.center))
            or n < 2
            or encoding.shape != (self.width,)
            or not 0 <= strength <= 1
            or not isinstance(steps, int)
            or steps < 0
            or not isinstance(preserve, int)
            or not 0 <= preserve <= x.shape[1]
            or not all(np.isfinite(v).all() for v in (depth, encoding, x))
        ):
            raise ValueError("Invalid reconstruction request")
        h = depth - depth.mean()
        if np.linalg.norm(h) > 1.0e-10:
            h /= np.linalg.norm(h)
        else:
            h[:] = 0.0

        if preserve:
            u, sv, _ = np.linalg.svd(
                np.column_stack([np.ones(n), h, x[:, :preserve]]), full_matrices=False
            )
            locked = u[:, sv > 1.0e-11 * sv.max()]

        def remove(v):
            if preserve:
                return v - locked @ (locked.T @ v)
            return v - v.mean(0) - np.outer(h, h @ v)

        v = remove(x)
        base = x - v
        s, q = np.linalg.eigh(v.T @ v / n)
        use = s > 1.0e-12 * max(1.0, s.max())
        if not use.any() or steps == 0 or strength == 0:
            return x.copy(), np.zeros(1)
        a = np.sqrt(s[use])
        b = q[:, use]
        u = v @ b / a
        factor = a[:, None] * b.T
        target = strength * encoding + (1.0 - strength) * self.encode(x)
        best = np.inf
        result = x.copy()
        trace = []
        m = 0.0
        second = 0.0
        for i in range(steps + 1):
            y = base + u @ factor
            e, g = self.loss(y, target)
            trace.append(e)
            if e < best:
                best = e
                result = y.copy()
            if i == steps or best < 1.0e-14:
                break
            g = remove(g @ factor.T)
            t = u.T @ g / n
            g -= u @ (0.5 * (t + t.T))
            m = 0.83 * m + 0.17 * g
            second = 0.94 * second + 0.06 * g * g
            rate = 0.045 * (1 - i / steps) + 0.002
            r = remove(u - rate * m / (np.sqrt(second) + 1.0e-10))
            d, f = np.linalg.eigh(r.T @ r / n)
            if d[0] < 1.0e-12:
                break
            u = r @ ((f / np.sqrt(d)) @ f.T)
        result[:, :preserve] = x[:, :preserve]
        return result, np.asarray(trace)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f["center"], f["scale"], f["axes"], bool(f["residual"]))
