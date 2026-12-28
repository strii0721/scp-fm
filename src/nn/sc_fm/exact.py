"""Exact secants of the affine CFM prior on an entire population state.

If the row-wise projected source and target covariances are A and B, choose
P with P.T A P = I and P.T B P = diag(lambda). The interpolated variances in
these coordinates are (1-t)^2 + t^2 lambda under independent CFM coupling.
The unresolved directions are transported using their scalar variance ratio.
"""

from dataclasses import dataclass

import numpy as np


def pooled(a, b):
    return 0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b


def slope(t, h, ratio):
    """Rationalized divided difference, including the instantaneous h=0 case."""
    now = np.sqrt((1 - t) ** 2 + t * t * ratio)
    end = np.sqrt((1 - t - h) ** 2 + (t + h) ** 2 * ratio)
    return (2 * (t * (ratio + 1) - 1) + h * (ratio + 1)) / (now * (now + end))


@dataclass
class Exact:
    basis: np.ndarray
    forward: np.ndarray
    inverse: np.ndarray
    ratio: np.ndarray
    tail: float

    @classmethod
    def build(cls, q, a, b, v0, v1):
        if (
            min(v0, v1) <= 0
            or q.ndim != 2
            or a.shape != b.shape
            or a.shape != (q.shape[1], q.shape[1])
        ):
            raise ValueError("Expected matched subspace and positive covariances")
        w, u = np.linalg.eigh(a)
        if w.min() <= 0:
            raise ValueError("Source is singular")
        t = (u / np.sqrt(w)) @ u.T
        v = t @ b @ t
        d, c = np.linalg.eigh((v + v.T) / 2)
        if d.min() <= 0:
            raise ValueError("Destination is singular")
        P = t @ c
        return cls(q, P, np.linalg.inv(P), d, float(v1 / v0))

    @classmethod
    def of(cls, m, pool=True):
        a, b = pooled(m.c0, m.c1) if pool else (m.c0, m.c1)
        x, y = pooled(m.v0, m.v1) if pool else (m.v0, m.v1)
        return cls.build(m.basis, a, b, x, y)

    def linear(self, t, h):
        if not 0 <= t <= t + h <= 1:
            raise ValueError("Time outside unit interval")
        return (self.forward * slope(t, h, self.ratio)) @ self.inverse, slope(
            t, h, self.tail
        )

    def velocity(self, z, t, h, drift):
        if (
            z.shape[-1] != len(self.basis)
            or not np.isfinite(z).all()
            or not np.isfinite(drift).all()
        ):
            raise ValueError("Nonfinite input or unexpected width")
        op, tail = self.linear(t, h)
        v = z - t * drift
        q = v @ self.basis
        return drift + tail * v + ((q @ op) - tail * q) @ self.basis.T

    def step(self, z, t, h, drift):
        return z + h * self.velocity(z, t, h, drift)
