"""Tight frames with uniform sensitivity for additive gene measurements."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from src.nn.pop_fm.beta.allocation.allocation import RANKS, Allocated
from src.nn.pop_fm.beta.sparse import frame


def polar(a):
    s, v = np.linalg.eigh(a @ a.T)
    if s.min() < 1e-12:
        raise ArithmeticError("Numerically singular projection")
    return (v / np.sqrt(s)) @ (v.T @ a)


def equipartition(a, passes=20, tol=1.0e-12):
    k, n = a.shape
    a = polar(a)
    for _ in range(passes):
        v = (a * a).sum(0)
        if abs(v - k / n).max() < tol:
            break
        a = polar(a / np.sqrt(v * (n / k)))
    return a


def coherence(a):
    b = a / np.linalg.norm(a, axis=0)
    c = abs(b.T @ b)
    return c[np.triu_indices(len(c), 1)]


@lru_cache(maxsize=64)
def smooth_frame(k, seed=14002, n=64):
    """Reduce extreme column correlations while preserving the signal energy.

    Orthogonal rows ensure white background noise after projection. Equal
    column lengths retain the original one-coordinate likelihood. For a
    large rank, optimize the smaller orthogonal complement, whose off-diagonal
    Gram entries have the opposite signs.
    """
    if n < 2 or n & (n - 1) or not 0 <= k <= n:
        raise ValueError("Expected a power-of-two block and valid rank")
    old = frame(k, seed, n)
    if k <= 1 or k >= n - 1:
        return old
    if k > n // 2:
        q = smooth_frame(n - k, seed, n)
        w = np.linalg.qr(q.T, mode="complete")[0][:, n - k :].T
    else:
        rng = np.random.default_rng([17101, seed, k, n])
        w = equipartition(old + rng.standard_normal((k, n)) * 0.035, 30)
        best = old
        bound = coherence(old).max()
        for power, count in [(4, 50), (8, 100), (16, 140), (32, 80)]:
            for j in range(count):
                # Tangent gradient on the Grassmann manifold. Renormalize columns
                # and rows after each step and monitor the feasible maximum.
                c = w.T @ w
                np.fill_diagonal(c, 0.0)
                d = (c / np.max(abs(c))) ** (power - 1)
                g = w @ d
                g -= (g @ w.T) @ w
                eta = (1 - j / count) * (0.025 * (8 / power) ** 0.65)
                w = equipartition(w - eta * g / max(np.linalg.norm(g), 1e-15), 4)
                if j % 10 == 9:
                    y = equipartition(w, 128)
                    val = coherence(y).max()
                    if val < bound:
                        best, bound = y, val
        w = best
    np.testing.assert_allclose(w @ w.T, np.eye(k), atol=2e-10)
    np.testing.assert_allclose((w * w).sum(0), k / n, atol=2e-10)
    # Complement optimization is never used if the original has better coherence.
    return np.ascontiguousarray(w if coherence(w).max() < coherence(old).max() else old)


@dataclass(frozen=True)
class Framed(Allocated):
    operators: np.ndarray | None = None

    @classmethod
    def convert(cls, base):
        mats = [smooth_frame(len(w)) for _, _, w in base.sections]
        v = np.concatenate(mats, axis=0) if mats else np.empty((0, 64))
        return cls(
            **{k: getattr(base, k) for k in Allocated.__dataclass_fields__}, operators=v
        )

    @cached_property
    def sections(self):
        start = self.exact
        cuts = 0
        blocks = []
        for rank in RANKS[-2:0:-1]:
            size = int((self.ranks == rank).sum()) * 64
            if not size:
                continue
            w = self.operators[cuts : cuts + rank]
            if (
                w.shape != (rank, 64)
                or not np.allclose(w @ w.T, np.eye(rank), atol=1e-9)
                or not np.allclose((w * w).sum(0), rank / 64, atol=1e-9)
            ):
                raise ValueError("Invalid frame")
            blocks.append((start, start + size, w))
            cuts += rank
            start += size
        if start != self.limit or cuts != len(self.operators):
            raise ValueError("Invalid frame sizes")
        return blocks
