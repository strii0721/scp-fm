"""Additive group projections with a target-blind posterior for sparse deviations."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.nn.pop_fm.beta.projection import BlockCodec, directions, inverse


@lru_cache(maxsize=24)
def frame(rank, seed, n):
    if rank == 0:
        return np.zeros((0, n))
    return directions(rank, seed, n)


def posterior(z, op, expected, rate=1 / 12000, tail=1 / 4000):
    """Orthogonal row operator, equal column norms and unit background variance.

    Each alternative shifts one coordinate; its amplitude has a normal prior.
    Marginalizing the amplitude reduces the likelihood ratio to a scalar one.
    Null-space correction leaves the received measurements unchanged.
    """
    k, n = op.shape
    if k == 0:
        return np.zeros((*z.shape[:-1], n))
    x = z @ op
    f = k / n
    u = x / np.sqrt(f)
    amplitude = np.maximum(0, expected)
    threshold = 1 - n * (rate + tail)
    if threshold <= 0 or rate <= 0 or tail <= 0:
        raise ValueError("Invalid mixture probabilities")

    def component(mean, var, prior):
        w = 1 + f * var
        r = u - np.sqrt(f) * mean
        loglike = 0.5 * (u * u - r * r / w - np.log(w)) + np.log(prior / threshold)
        estimate = mean + np.sqrt(f) * var * r / w
        return loglike, estimate

    a, va = component(-0.90 * amplitude, 1.0 + (0.14 * amplitude) ** 2, rate)
    b, vb = component(0.0, 36.0, tail)
    h = np.maximum(np.maximum(a.max(-1, keepdims=True), b.max(-1, keepdims=True)), 0)
    pa, pb = np.exp(a - h), np.exp(b - h)
    delta = (pa * va + pb * vb) / (np.exp(-h) + (pa + pb).sum(-1, keepdims=True))
    return x + delta - (delta @ op.T) @ op


@dataclass(frozen=True)
class SparseCodec(BlockCodec):
    intercept: np.ndarray | None = None
    strategy: str = "posterior"

    @property
    def n_mean(self):
        return self.exact + sum(
            (j - i) // w.shape[1] * len(w) for i, j, w in self.sections
        )

    @property
    def sections(self):
        return [
            (self.exact, self.split, self.upper),
            (self.split, len(self.order), self.lower),
        ]

    @classmethod
    def make(cls, old, baseline, exact, rank, low=4, n=128):
        if not 0 <= exact < old.split or exact % n or old.split % n:
            raise ValueError("Exact and split must be aligned")
        order = old.order[old.order < len(old.avg)]
        order = np.r_[order, np.arange(len(order), n * ((len(order) + n - 1) // n))]
        axes = old.basis.axes
        intercept = (
            baseline.astype(float)
            - ((baseline - old.basis.center).astype(float) @ axes) @ axes.T
        )
        return cls(
            old.ref,
            order,
            old.noise,
            old.split,
            frame(rank, 12101, n),
            frame(low, 12102, n),
            exact,
            True,
            intercept,
        )

    def predict(self, q, d):
        return self.intercept + q.astype(float) @ self.basis.axes.T

    def standardized(self, r):
        v = np.pad(
            r / self.noise,
            [(0, 0)] * (r.ndim - 1) + [(0, len(self.order) - len(self.avg))],
        )
        return v[..., self.order]

    def project(self, residual):
        x = self.standardized(residual)
        a = [x[..., : self.exact]]
        for i, j, w in self.sections:
            n = w.shape[1]
            y = x[..., i:j].reshape(*x.shape[:-1], (j - i) // n, n) @ w.T
            a.append(y.reshape(*x.shape[:-1], (j - i) // n * len(w)))
        return np.concatenate(a, -1)

    def residual(self, z, correct=True):
        center = self.predict(z[..., self.n_mean : self.depth_index], None)
        return self.restore_mean(z, correct, False) - center

    def restore_mean(self, z, correct=True, clip=True):
        if z.shape[-1] != self.width or not np.isfinite(z).all():
            raise ValueError("Unexpected encoded population")
        m = self.predict(z[..., self.n_mean : self.depth_index], None)
        bg = self.standardized(m)
        strategy = self.strategy if correct else "linear"
        if strategy not in ("posterior", "peak", "linear"):
            raise ValueError("Unknown readout")
        parts = [z[..., : self.exact]]
        start = self.exact
        for i, j, w in self.sections:
            n = w.shape[1]
            count = (j - i) // n
            end = start + count * len(w)
            y = z[..., start:end].reshape(*z.shape[:-1], count, len(w)).astype(float)
            if len(w) == 0 or strategy == "posterior":
                r = posterior(y, w, bg[..., i:j].reshape(*y.shape[:-1], n))
            else:
                r = inverse(y, w, strategy == "peak")
            parts.append(r.reshape(*z.shape[:-1], j - i))
            start = end
        values = np.empty_like(bg)
        values[..., self.order] = np.concatenate(parts, axis=-1)
        x = m + values[..., : m.shape[-1]] * self.noise
        return x.clip(0, 9.211) if clip else x

    @classmethod
    def load(cls, path, ref):
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
        d.update(
            exact=int(d["exact"]),
            split=int(d["split"]),
            strategy=str(d["strategy"]),
            orthogonal=bool(d["orthogonal"]),
        )
        return cls(ref, **d)
