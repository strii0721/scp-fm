"""Compact nonlinear population signature with conditional reference selection."""

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad


class Signature:
    width = 2304

    def __init__(self, genes, seed=10401):
        rng = np.random.default_rng(seed)
        self.g = genes
        self.bucket = rng.integers(2048, size=genes)
        self.sign = rng.choice([-1.0, 1.0], size=genes)
        self.order = self.bucket.argsort()
        self.unique, self.starts = np.unique(self.bucket[self.order], return_index=True)
        self.freq = np.geomspace(1.0, 256.0, 32)

    def radial(self, x):
        if x.ndim != 2 or x.shape[1] != self.g or len(x) == 0:
            raise ValueError("Invalid cells or gene panel")
        xs = [np.sqrt(np.mean(x * x, axis=1, dtype=float))]
        xs.extend(np.cos(i * x).mean(1, dtype=float) for i in (3, 9, 36))
        q = []
        for u, w in zip(xs, [0.5, 1.0, 0.25, 1.0], strict=True):
            a = u[:, None] * self.freq
            q.extend((w * np.cos(a), w * np.sin(a)))
        return np.hstack(q), xs[-1]

    def cells(self, x):
        rad, h = self.radial(x)
        z = np.zeros((len(x), 2048))
        w = x * self.sign
        z[:, self.unique] = np.add.reduceat(w[:, self.order], self.starts, axis=1)
        return np.column_stack((rad, z * h[:, None]))

    def encode(self, x):
        rad, h = self.radial(x)
        weight = h @ x / len(x)
        v = np.bincount(self.bucket, weights=weight * self.sign, minlength=2048)
        return np.r_[rad.mean(0), v]

    def select(self, candidates, goal, n):
        """Greedy kernel herding, without replacement, on reference features only."""
        if (
            not 0 < n <= len(candidates)
            or goal.shape != (self.width,)
            or not np.isfinite(goal).all()
        ):
            raise ValueError("Invalid reference count or goal")
        d = candidates - goal
        gram = d @ d.T
        score = gram.diagonal().copy()
        pick = []
        for _ in range(n):
            j = int(np.argmin(score))
            pick.append(j)
            score += 2 * gram[j]
            score[j] = np.inf
        return np.array(pick)


class Augmented:
    def __init__(self, codec):
        self.codec = codec
        self.signature = Signature(len(codec.avg))
        self.width = codec.width + self.signature.width

    def encode(self, counts):
        return np.r_[
            self.codec.encode(counts), self.signature.encode(expression(pad(counts)))
        ].astype("f")

    def decode(self, z, bank, n=128, seed=17, sweeps=2, known=None):
        if z.shape != (self.width,):
            raise ValueError("Wrong signature width")
        pool = self.signature.cells(expression(pad(bank)))
        ix = self.signature.select(pool, z[self.codec.width :], n)
        return self.codec.decode(z[: self.codec.width], bank[ix], seed, sweeps, known)
