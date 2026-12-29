"""A fixed-width, continuous measurement of a population's largest innovations.

All sparse support information is recovered from floats. No gene index or
condition identifier accompanies a message. Encoding is positively homogeneous
but is not affine. The inverse is approximate and need not be continuous.
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np


@lru_cache(maxsize=5)
def dictionary(size, genes):
    if not (2 <= size < genes):
        raise ValueError("Require a compressive spherical dictionary")
    a = np.random.default_rng([26500, size, genes]).normal(size=(size, genes))
    v = (a / np.linalg.norm(a, axis=0)).astype("f")
    v.setflags(write=False)
    return v


def residual(b, mean):
    h = mean.astype(float)
    x = h - b.predict((h - b.basis.center) @ b.basis.axes, None)
    return (x - (x @ b.extra) @ b.extra.T) / b.noise


@dataclass(frozen=True)
class Excursions:
    genes: int
    width: int
    count: int

    def __post_init__(self):
        if not (1 <= self.count < self.width - 1 < self.genes):
            raise ValueError("Invalid support or state dimensions")

    @property
    def basis(self):
        return dictionary(self.width - 1, self.genes)

    def encode(self, x):
        if x.shape[-1] != self.genes or not np.isfinite(x).all():
            raise ValueError("Invalid standardized innovations")
        u = x.reshape(-1, self.genes)
        s = self.count
        # A tie at the cutoff contributes zero whichever side it falls on.
        ix = np.argpartition(-abs(u), s, axis=1)[:, : s + 1]
        v = np.take_along_axis(u, ix, axis=1)
        cutoff = abs(v[:, s:])
        amp = v[:, :s]
        a = np.sign(amp) * (abs(amp) - cutoff).clip(0)
        y = np.einsum("bn,bnd->bd", a, self.basis.T[ix[:, :s]])
        return (
            np.column_stack([y, cutoff]).reshape(*x.shape[:-1], self.width).astype("f")
        )

    def unpack(self, y):
        if y.shape[-1] != self.width or not np.isfinite(y).all():
            raise ValueError("Invalid excursion code")
        z = y.reshape(-1, self.width).astype("f", copy=False)
        obs = z[:, :-1]
        e = obs
        cols = np.empty((len(obs), 0), int)
        u = np.arange(len(obs))
        for step in range(self.count):
            score = np.abs(e @ self.basis)
            np.put_along_axis(score, cols, -1.0, axis=1)
            cols = np.column_stack([cols, score.argmax(1)])
            f = self.basis.T[cols].astype(float)
            gram = f @ f.swapaxes(-2, -1)
            c = np.linalg.solve(gram + np.eye(step + 1) * 1e-8, f @ obs[..., None])[
                ..., 0
            ]
            e = (obs - np.einsum("bs,bsd->bd", c, f)).astype("f")
        err = np.linalg.norm(e, axis=1, keepdims=True)
        value = c + np.sign(c) * z[:, -1:].clip(0)
        # Orthogonal matching pursuit may pick extra columns on a tie or an
        # off-manifold message. Downweight small or unresolved coefficients.
        trust = np.clip(abs(c) / (0.20 + 0.6 * err), 0, 1)
        return cols, value, trust, err[u, 0]


class Reconcile:
    """Regularized conditioning within the null space of the main measurements."""

    def __init__(self, b):
        self.b = b

    @cached_property
    def factors(self):
        b = self.b
        g = len(b.avg)
        pos = np.argsort(b.order)[:g]
        groups = (g + 63) // 64
        blocks = np.broadcast_to(np.eye(64), (groups, 64, 64)).copy()
        blocks[: b.exact // 64] = 0
        for i, j, w in b.sections:
            if i % 64 or j % 64 or w.shape[1] != 64:
                raise ValueError("Expected 64-gene blocks")
            blocks[i // 64 : j // 64] -= w.T @ w
        q = b.unobserved((b.noise[:, None] * b.directions).T).T
        qinv = (b.correction / b.noise).T
        return pos, blocks, q, qinv

    def gram(self, idx):
        pos, blocks, q, qinv = self.factors
        j = pos[idx]
        block, t = j // 64, j % 64
        a = blocks[block[:, :, None], t[:, :, None], t[:, None, :]]
        a *= block[:, :, None] == block[:, None, :]
        return a - q[idx] @ qinv[idx].swapaxes(-1, -2)

    def project(self, v):
        b = self.b
        y = b.unobserved(v) * b.noise
        return y - (y @ b.directions) @ b.correction

    def refine(self, mean, start, est, ridge=0.03):
        """mean is the unrestricted main inverse, start its location prediction."""
        b = self.b
        idx, value, trust, _ = est
        n = len(idx)
        if mean.shape != start.shape or mean.size != n * len(b.avg) or ridge <= 0:
            raise ValueError("Check batch and regularization")
        r = (mean - start).reshape(n, -1) / b.noise
        diff = value - np.take_along_axis(r, idx, axis=1)
        a = self.gram(idx)
        # Zero confidence removes a condition exactly without a singular solve.
        w = np.sqrt(trust)
        h = w[:, :, None] * a * w[:, None, :] + ridge * np.eye(idx.shape[1])
        coeff = np.linalg.solve(h, (w * diff)[..., None])[..., 0] * w
        delta = np.zeros_like(r)
        np.put_along_axis(delta, idx, coeff, axis=1)
        return mean + self.project(delta).reshape(mean.shape)
