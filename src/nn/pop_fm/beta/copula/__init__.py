"""Gaussian factor copula for conditional integer generation with no cell bank."""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from src.nn.pop_fm.beta.template import Template
from src.nn.pop_fm.beta.imputation.integers import ConstrainedDecoder


def gaussian_scores(n):
    if n < 2:
        raise ValueError("At least two cells required")
    law = NormalDist()
    z = np.array([law.inv_cdf((i + 0.5) / n) for i in range(n)])
    return z / z.std()


class Ranks(Template):
    def __init__(self, score, ld, quantiles):
        n, g = score.shape
        self.n = n
        self.z = np.empty(3 * g + 2)
        self.ld = ld
        self.order = np.argsort(score, axis=0, kind="stable")
        self.sorted = quantiles
        self.fallback = np.linspace(0.1, 1.0, n)[:, None]


class ConditionalDecoder(ConstrainedDecoder):
    def __init__(self, basis, ranks, seed):
        self.b = basis
        self.seed = seed
        self.template = ranks


@dataclass(frozen=True)
class Copula:
    loadings: np.ndarray
    depth: np.ndarray
    quantiles: np.ndarray

    @classmethod
    def fit(cls, counts, basis, seed=11001, knots=128):
        n, g = counts.shape
        if (
            n <= basis.axes.shape[1] + 1
            or counts.dtype.kind not in "iu"
            or counts.min() < 0
            or counts.sum(1).min() <= 0
            or g != len(basis.center)
            or knots < 2
        ):
            raise ValueError("Expected training controls on the same gene panel")
        rng = np.random.default_rng(seed)
        total = counts.sum(1, dtype=float)
        ld = np.log(total)
        lookup = gaussian_scores(n)
        z = lookup[np.argsort(np.argsort(ld, kind="stable"), kind="stable")]
        proj = np.zeros((n, basis.axes.shape[1]))
        for j in range(0, g, 256):
            sl = slice(j, j + 256)
            x = np.log1p(counts[:, sl] * (10000 / total[:, None]))
            proj += x @ basis.axes[sl]
        design = np.column_stack((z, proj - proj.mean(0)))
        q = np.linalg.qr(design, mode="reduced")[0] * np.sqrt(n)
        q[:, 0] = z
        positions = np.minimum(
            n - 1, ((np.arange(knots) + 0.5) / knots * n).astype(int)
        )
        quantiles = np.empty((knots, g), dtype=np.float16)
        weights = np.empty((q.shape[1], g), dtype=np.float32)
        for j in range(0, g, 256):
            sl = slice(j, j + 256)
            x = np.log1p(counts[:, sl] * (10000 / total[:, None]))
            jitter = rng.random(x.shape) * np.exp(0.4 * (ld - ld.mean())[:, None])
            ix = np.argsort(
                np.where(x > 0, x, -1 / (jitter + 0.0001)), axis=0, kind="stable"
            )
            quantiles[:, sl] = np.take_along_axis(x, ix[positions], axis=0)
            ranks = np.empty_like(x)
            np.put_along_axis(ranks, ix, lookup[:, None], axis=0)
            weights[:, sl] = (q.T @ ranks) / n
        weights /= np.maximum(1, np.linalg.norm(weights, axis=0) / 0.999)
        return cls(weights, np.sort(ld)[positions], quantiles)

    def draw(self, n, seed=17, mode="factor"):
        if mode not in ("factor", "depth", "independent") or n < 2:
            raise ValueError(
                "Expected factor, depth or independent noise and at least two cells"
            )
        rng = np.random.default_rng(seed)
        k, g = self.loadings.shape
        d = {"factor": k, "depth": 1, "independent": 0}[mode]
        h = rng.standard_normal((n, k), dtype=np.float32)
        noise = rng.standard_normal((n, g), dtype=np.float32)
        weight = self.loadings[:d]
        sd = np.sqrt(np.maximum(0, 1 - np.sum(weight**2, axis=0)))
        score = h[:, :d] @ weight + noise * sd
        pos = np.minimum(
            len(self.depth) - 1,
            ((np.arange(n) + 0.5) * len(self.depth) / n).astype(int),
        )
        ld = self.depth[pos][np.argsort(np.argsort(h[:, 0]))]
        return Ranks(score, ld, self.quantiles[pos].astype(float))

    def decoder(self, basis, n, seed=17, mode="factor"):
        if self.loadings.shape[1] != len(basis.center):
            raise ValueError("Gene panel size mismatch")
        return ConditionalDecoder(basis, self.draw(n, seed, mode), seed)

    def decode(self, codec, z, n=128, seed=17, mode="factor", sweeps=2):
        return self.decoder(codec.basis, n, seed, mode).decode(codec.lift(z), sweeps)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))
