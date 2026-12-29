"""Measure every gene innovation in a fixed number of orthogonal coordinates."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from src.nn.pop_fm.beta.compact.mixed import Mixed
from src.nn.pop_fm.beta.allocation import rank_genes


@lru_cache(maxsize=256)
def frame(rank, n):
    """Orthogonal real sine/cosine pairs, with equal column norm at any size."""
    if n < rank + 2 or rank % 2 or rank <= 0 or n >= 3000:
        raise ValueError("Invalid innovation frame")
    rng = np.random.default_rng([26200, rank, n])
    best = np.inf
    for _ in range(32):
        indices = rng.choice((n - 1) // 2, rank // 2, replace=False) + 1
        x = np.zeros(n)
        x[indices] = x[n - indices] = 1.0
        # Every pairwise inner product is a cyclic translation.
        v = np.abs(np.fft.ifft(x).real[1:]).max()
        if v < best:
            best = v
            choice = indices
    t = (2 * np.pi / n) * np.outer(choice, np.arange(n))
    a = np.vstack([np.sin(t), np.cos(t)]) * np.sqrt(2 / n)
    return a * rng.choice([-1.0, 1.0], n)


def partition(variance, budget, method):
    n = len(variance)
    if (
        method not in ("equal", "tilt", "wide")
        or budget % 8
        or budget > n // 2
        or budget < 8
    ):
        raise ValueError("Check the fixed width, group count and design")
    rank = 32 if method == "wide" else 16
    while budget % rank or budget // rank < max(1, int(np.ceil(n / 2450))):
        rank //= 2
        if rank < 4:
            raise ValueError(
                "Insufficient measurements for the requested number of genes"
            )
    groups = budget // rank
    weight = np.ones(n)
    if method == "tilt":
        v = variance / np.mean(variance).clip(1.0e-10)
        v = v.clip(0, 3)
        f = min(0.5, max(0.0, 1.0 - n / (2800 * groups)))
        weight = (1 - f) + f * v / v.mean().clip(1.0e-10)
    t = np.linspace(0, weight.sum(), groups + 1)
    pos = np.searchsorted(np.r_[0.0, weight.cumsum()], t - 0.5)
    pos[0], pos[-1] = 0, n
    sizes = np.diff(pos)
    if sizes.min() < rank + 2 or sizes.max() >= 3000:
        raise ValueError("Infeasible innovation frame sizes")
    return np.column_stack([np.full(groups, rank, int), sizes])


@dataclass(frozen=True)
class Coverage(Mixed):
    @classmethod
    def make(cls, b, budget, method):
        g = len(b.avg)
        order = rank_genes(b, "blend")[:g]
        sizes = partition(b.noise[order].astype(float) ** 2, budget, method)
        return cls(
            b.ref,
            order,
            b.noise,
            g,
            b.upper,
            b.lower,
            0,
            True,
            b.intercept,
            "fit",
            b.extra,
            g,
            True,
            sizes,
            1,
        )

    @cached_property
    def sections(self):
        out = []
        lo = 0
        for r, n in self.ranks:
            w = frame(int(r), int(n))
            if out and out[-1][-1] is w:
                out[-1] = (out[-1][0], lo + n, w)
            else:
                out.append((lo, lo + n, w))
            lo += n
        if lo != len(self.avg) or self.exact or self.limit != len(self.avg):
            raise ValueError("Incomplete coverage")
        return out
