"""Equal-width additive nonlinear statistics of a population of projected cells.

The conditioning target can be decoded from the population alone. Optimization
keeps the provided first and second moments, and never needs cell identities.
"""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.histograms import histogram


def centered(x):
    x = np.asarray(x, dtype=float)
    d = x.mean(0)
    u = x - d
    return d, u.T @ u / len(u)


def factor(x, inverse=False):
    v, q = np.linalg.eigh((x + x.T) * 0.5)
    if inverse:
        w = 1 / np.sqrt(v.clip(1e-10))
    else:
        w = np.sqrt(v.clip(0))
    return (q * w) @ q.T


def white(x):
    center, cov = centered(x)
    return (x - center) @ factor(cov, True)


def kmeans(x, n, seed, iterations=28):
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), n, replace=False)].copy()
    for _ in range(iterations):
        i = np.argmax(x @ centers.T - 0.5 * (centers**2).sum(-1), axis=1)
        hot = np.eye(n)[i]
        use = hot.sum(0) > 0
        centers[use] = (hot[:, use].T @ x) / hot.sum(0)[use, None]
    return centers


def nearest(x, c):
    dist = (x * x).sum(-1, keepdims=True) + (c * c).sum(-1) - 2 * x @ c.T
    return dist.argmin(1), dist.min(1)


def local(x, centers):
    y = x @ centers.T - 0.5 * (centers * centers).sum(-1)
    e = np.exp(y - y.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    r = np.column_stack([np.ones(len(x)), x, 0.5 * (x[:, 1:] ** 2 - 1)])
    return p, r


@dataclass
class JointShape:
    offset: np.ndarray
    scale: np.ndarray
    from_factors: np.ndarray
    centers: np.ndarray
    directions: np.ndarray
    grid: np.ndarray
    reference: np.ndarray

    @classmethod
    def fit(cls, points, h, seed=13101):
        if points.shape != (len(h), 8) or h.ndim != 2 or len(h) < 256:
            raise ValueError("Expected at least 256 aligned training rows")
        mean = points.mean(0)
        scale = points.std(0).clip(1e-7)
        x = (points - mean) / scale
        centers = kmeans(x, 16, seed)
        a = np.linalg.lstsq(h.astype(float), x, rcond=1.0e-9)[0]
        np.testing.assert_allclose(h @ a, x, atol=0.002)
        rng = np.random.default_rng(seed)
        g = rng.normal(size=(8, 128)) / np.sqrt(8)
        g *= np.tile([0.6, 1.0, 1.5, 2.25], 32)
        ids = rng.choice(len(h), 256, replace=False)
        return cls(mean, scale, a, centers, g, np.linspace(-4, 4, 33), white(x[ids]))

    @staticmethod
    def points(counts, basis):
        p = basis.projected(pad(counts))[:, :7]
        return np.column_stack([np.log(counts.sum(1, dtype=float)), p])

    def project(self, counts, basis):
        return (self.points(counts, basis) - self.offset) / self.scale

    def vector(self, x, mode):
        if x.ndim != 2 or x.shape[1] != 8 or len(x) < 1 or not np.isfinite(x).all():
            raise ValueError("Expected finite projected cells")
        if mode == "hist":
            return histogram(x, self.grid).astype(float)
        if mode == "wave":
            w = x @ self.directions
            return np.r_[np.cos(w).mean(0), np.sin(w).mean(0)]
        if mode == "local":
            p, v = local(x, self.centers)
            return (p.T @ v / len(x)).ravel()
        raise ValueError(mode)

    def residual(self, x, mode):
        center, cov = centered(x)
        return self.vector(x, mode) - self.reference_at(center, cov, mode)

    def reference_at(self, center, cov, mode):
        return self.vector(center + self.reference @ factor(cov), mode)

    def loss(self, x, target, mode):
        """Return half squared error and n times its derivative in x."""
        if mode == "hist":
            # Cumulative masses permit movement between non-adjacent bins.
            e = (self.vector(x, mode) - target).reshape(8, -1).cumsum(axis=-1)
            step = self.grid[1] - self.grid[0]
            z = (x - self.grid[0]) / step
            i = z.astype(int).clip(0, 31)
            g = -e[np.arange(8), i] / step
            g[(z <= 0) | (z >= 32)] = 0
            return 0.5 * (e * e).sum(), g
        if mode == "wave":
            w = x @ self.directions
            a = np.cos(w)
            b = np.sin(w)
            e = np.r_[a.mean(0), b.mean(0)] - target
            g = (-b * e[:128] + a * e[128:]) @ self.directions.T
            return 0.5 * e @ e, g
        if mode == "local":
            p, v = local(x, self.centers)
            e = p.T @ v / len(x) - target.reshape(16, 16)
            a = v @ e.T
            g = (p * (a - (p * a).sum(-1, keepdims=True))) @ self.centers
            u = p @ e
            g += u[:, 1:9]
            g[:, 1:] += x[:, 1:] * u[:, 9:]
            return 0.5 * (e * e).sum(), g
        raise ValueError(mode)

    def solve(self, init, center, cov, target=None, mode="local", iterations=48):
        if init.ndim != 2 or init.shape[1] != 8 or len(init) <= 8 or iterations < 0:
            raise ValueError("Expected a sample with enough rows to match eight axes")
        root = factor(cov)

        def constrain(v):
            return center + white(v) @ root

        y = constrain(init)
        if target is None:
            return y
        if target.shape != (256,) or not np.isfinite(target).all():
            raise ValueError("Expected 256 shape coordinates")
        best = np.inf
        result = y
        v = 0.0
        w = 0.0
        for i in range(iterations + 1):
            err, g = self.loss(y, target, mode)
            if err < best:
                best = err
                result = y
            if i == iterations:
                break
            # Project the gradient onto the tangent of the moment constraints.
            u = y - center
            g -= g.mean(0)
            e, q = np.linalg.eigh(cov)
            j = q.T @ (u.T @ g / len(u)) @ q
            b = (j + j.T) / (e[:, None] + e).clip(1e-8)
            g -= u @ (q @ b @ q.T)
            v = 0.85 * v + 0.15 * g
            w = 0.95 * w + 0.05 * g * g
            rate = 0.082 * (1 - i / iterations) + 0.006
            y = constrain(y - rate * v / (np.sqrt(w) + 1e-9))
        return result

    def save(self, p):
        np.savez(p, **vars(self))

    @classmethod
    def load(cls, p):
        with np.load(p, allow_pickle=False) as f:
            return cls(**dict(f))
