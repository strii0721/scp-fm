"""A depth marginal plus 16 weighted local populations at a fixed width of 256."""

import numpy as np

from src.nn.pop_fm.beta.local import JointShape, factor, local, white
from src.nn.pop_fm.beta.histograms import histogram, probabilities


def quantiles(code, grid, rank):
    p = probabilities(code, 33)[0]
    used = p > 1e-9
    t = np.cumsum(p) - 0.5 * p
    levels = (np.arange(len(rank)) + 0.5) / len(rank)
    z = np.interp(levels, t[used], grid[used])
    if z.std() < 1e-8:
        z = levels
    v = np.empty_like(z)
    v[rank] = (z - z.mean()) / z.std()
    return v


class DepthLocal(JointShape):
    def vector(self, x, mode="mixed"):
        if mode != "mixed":
            return super().vector(x, mode)
        if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all() or len(x) < 1:
            raise ValueError("Expected 8 projected scores")
        p, r = local(x, self.centers)
        h = histogram(x[:, :1], self.grid)
        return np.r_[h, (p.T @ r[:, :14] / len(x)).ravel()]

    def mixed_loss(self, y, target):
        """Squared discrepancy and n/2 times its derivative in the free columns."""
        p, w = local(y, self.centers)
        w = w[:, :14]
        e = p.T @ w / len(y) - target.reshape(16, 14)
        err = (e * e).sum()
        r = w @ e.T
        g = (p * (r - (p * r).sum(-1, keepdims=True))) @ self.centers[:, 1:]
        dr = p @ e
        g += dr[:, 2:9]
        g[:, :5] += y[:, 1:6] * dr[:, 9:14]
        return err, g

    def solve(self, init, center, cov, target=None, mode="mixed", iterations=48):
        if mode != "mixed" or target is None:
            return super().solve(init, center, cov, target, mode, iterations)
        if target.shape != (256,) or not np.isfinite(target).all() or iterations < 0:
            raise ValueError("Unexpected shape input")
        rank = np.argsort(init[:, 0], kind="stable")
        v = quantiles(target[:32], self.grid, rank)[:, None]
        # For zero depth variance the prescribed cross moments vanish as well.
        if cov[0, 0] < 1e-10:
            v *= 0
        a = cov[0] / np.sqrt(max(cov[0, 0], 1e-10))
        base = center + v * a
        tail = cov[1:, 1:] - np.outer(a[1:], a[1:])
        root = factor(tail)

        def center_residual(x):
            return x - x.mean(0) - v @ (v.T @ x / len(x))

        def normalize(x):
            return white(center_residual(x)) @ root

        u = normalize(init[:, 1:])
        best = np.inf
        momentum = 0.0
        variance = 0.0
        d, q = np.linalg.eigh(tail)
        for i in range(iterations + 1):
            y = base.copy()
            y[:, 1:] += u
            err, g = self.mixed_loss(y, target[32:])
            if err < best:
                best = err
                result = y
            if i == iterations:
                break
            g = center_residual(g)
            mat = q.T @ (u.T @ g / len(u)) @ q
            b = (mat + mat.T) / (d[:, None] + d).clip(1e-8)
            g -= u @ (q @ b @ q.T)
            momentum = 0.85 * momentum + 0.15 * g
            variance = 0.95 * variance + 0.05 * g * g
            rate = 0.082 * (1 - i / iterations) + 0.006
            u = normalize(u - rate * momentum / (np.sqrt(variance) + 1e-9))
        return result


def attenuate(target, base, local_strength=1.0, depth_strength=1.0):
    if not 0 <= local_strength <= 1 or not 0 <= depth_strength <= 1:
        raise ValueError("Invalid attenuation")
    scale = np.r_[np.full(32, depth_strength), np.full(224, local_strength)]
    return base + scale * (target - base)
