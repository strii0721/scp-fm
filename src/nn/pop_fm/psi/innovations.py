"""Conditional sampling in the null space of all transported mean measurements."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Innovations:
    sd: np.ndarray
    baseline: np.ndarray

    @classmethod
    def fit(cls, model, training):
        b = model.field.codec.model.codec
        g = len(model.genes)
        means = training["controls"][:, :g].astype(float)
        p = means - b.basis.center
        q = b.directions
        r = p - (p @ q) @ q.T
        return cls(r.std(axis=0, ddof=1), means.mean(axis=0))

    def draw(self, b, mu, seed):
        if mu.shape != self.sd.shape or mu.ndim != 1 or not np.isfinite(mu).all():
            raise ValueError("Unexpected gene mean vector")
        rng = np.random.default_rng([15001, seed])
        # The variance of rare counts decreases towards zero. The finite floor
        # in the ratio prevents unstable extrapolation for barely observed genes.
        std = self.sd * np.sqrt(((mu + 1.0e-5) / (self.baseline + 1.0e-5)).clip(0, 3))
        intensity = np.square(mu / std.clip(1.0e-6)).clip(0, 1.0e9)
        w = rng.poisson(intensity)
        change = (w - intensity) * std / np.sqrt(intensity.clip(1.0e-6))
        a = b.unobserved((change / b.noise)[None])[0] * b.noise
        return a - (a @ b.directions) @ b.correction

    def replace(self, b, full, delta, amount):
        if not 0 <= amount <= 2:
            raise ValueError("Invalid noise amplitude")
        if amount == 0:
            return full
        g = len(self.sd)
        mean = (full[:g] + amount * delta).clip(0, 9.211)
        # Keep the transported covariance after changing the marginal means.
        basis = b.basis
        q = (full[:g] - basis.center) @ basis.axes
        w = (mean - basis.center) @ basis.axes
        depth = full[3 * g] - basis.log_depth
        a = np.r_[q, depth]
        c = np.r_[w, depth]
        i, j = np.triu_indices(len(c))
        x = b.ref.marginal.expand(np.r_[mean, full[3 * g :]]).astype(float)
        x[3 * g : 3 * g + 2] = full[3 * g : 3 * g + 2]
        x[3 * g + 2 :] = full[3 * g + 2 :] + (c[i] * c[j] - a[i] * a[j])[:-1]
        return x

    def save(self, path):
        np.savez(path, sd=self.sd, baseline=self.baseline)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f["sd"], f["baseline"])


def samples(m, prior, y, draw, variants):
    full, h = m.lift(y)
    b = m.field.codec.model.codec
    mean = full[: len(m.genes)]
    delta = prior.draw(b, mean, draw)
    cache = {}
    for key, amount, sweeps in variants:
        if amount not in cache:
            a = prior.replace(b, full, delta, amount)
            reader = m.codec.reader(h, draw)
            initial = reader.marginal(a)
            cache[amount] = a, reader, initial
        a, reader, initial = cache[amount]
        result = (
            reader.shape(initial.copy(), a, sweeps)
            if sweeps
            else initial[:, : len(mean)]
        )
        yield key, result
