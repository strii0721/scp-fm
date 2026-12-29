"""Distinct latent scores for detection and ranking of positive expression."""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from src.nn.pop_fm.beta.template import Template, project
from src.nn.pop_fm.beta.copula import ConditionalDecoder, Ranks, gaussian_scores


class HurdleRanks(Ranks):
    def __init__(self, presence, positive, ld, table):
        super().__init__(presence, ld, table)
        self.positive = positive

    def decode(self, z):
        n = self.n
        g = self.order.shape[1]
        prob = project(z)[g : 2 * g]
        k = np.rint(prob * n).clip(0, n).astype(int)
        row = np.arange(n)[:, None]
        active = row >= n - k
        support = np.zeros_like(active)
        np.put_along_axis(support, self.order, active, axis=0)
        # Select cells by detection score, then sort only the active cells by positive ranks.
        x = np.where(support, self.positive, -np.inf)
        r = Ranks(x, self.ld, self.sorted)
        quantile = np.maximum(0, (row - n + k + 0.5) / k.clip(1))
        index = np.minimum(
            len(self.sorted) - 1, (len(self.sorted) * quantile).astype(int)
        )
        r.sorted = np.take_along_axis(self.sorted, index, axis=0).astype(float)
        return Template.decode(r, z)


def loadings(m, n):
    law = NormalDist()
    p = np.clip(m / n, 0.003, 0.997)
    return np.maximum(np.array([law.pdf(law.inv_cdf(float(a))) for a in p]), 0.02) * n


def norm_cap(w, cap=0.97):
    return w / np.maximum(1, np.linalg.norm(w, axis=0) / cap)


@dataclass(frozen=True)
class Hurdle:
    factors: np.ndarray
    presence: np.ndarray
    positive: np.ndarray
    table: np.ndarray
    ldmean: float
    ldsd: float

    @classmethod
    def fit(cls, counts, basis, knots=96):
        n, g = counts.shape
        if (
            n <= basis.axes.shape[1] + 2
            or counts.dtype.kind not in "iu"
            or counts.min() < 0
            or counts.sum(1).min() <= 0
            or g != len(basis.center)
        ):
            raise ValueError("Invalid training controls")
        total = counts.sum(1, dtype=float)
        ld = np.log(total)
        detected = (counts > 0).mean(1)
        proj = np.zeros((n, basis.axes.shape[1]))
        for j in range(0, g, 256):
            sl = slice(j, j + 256)
            x = np.log1p(counts[:, sl] * (10000 / total[:, None]))
            proj += x @ basis.axes[sl]
        design = np.column_stack((ld, detected, proj))
        q = np.linalg.qr(design - design.mean(0), mode="reduced")[0] * np.sqrt(n)
        q[:, 0] *= np.sign(q[:, 0] @ ld)
        table = np.empty((knots, g), dtype=np.float16)
        pa = np.empty((q.shape[1], g), dtype=np.float32)
        pb = np.empty_like(pa)
        lookup = gaussian_scores(n)
        row = np.arange(n)[:, None]
        for j in range(0, g, 256):
            sl = slice(j, j + 256)
            x = np.log1p(counts[:, sl] * (10000 / total[:, None]))
            valid = x > 0
            m = valid.sum(0)
            pa[:, sl] = (q.T @ valid) / loadings(m, n)
            ix = np.argsort(x, axis=0, kind="stable")
            pos = n - m + (((np.arange(knots) + 0.5)[:, None] / knots) * m).astype(int)
            table[:, sl] = np.take_along_axis(
                x, np.take_along_axis(ix, pos.clip(0, n - 1), axis=0), axis=0
            )
            r = (row - n + m + 0.5) / m.clip(1)
            rank = np.where(r > 0, lookup[(r * n).astype(int).clip(0, n - 1)], 0)
            score = np.empty_like(x)
            np.put_along_axis(score, ix, rank, axis=0)
            pb[:, sl] = (q.T @ score) / (m + 50)
        return cls(
            q.astype("f"),
            norm_cap(pa),
            norm_cap(pb),
            table,
            float(ld.mean()),
            float(ld.std()),
        )

    def draw(self, n, seed=17, mode="mixture", strength=1.0, transform=None):
        if mode not in ["normal", "mixture"] or n < 2 or strength <= 0:
            raise ValueError("Invalid factor distribution or sample size")
        rng = np.random.default_rng(seed)
        h = rng.standard_normal((n, self.factors.shape[1]), dtype="f")
        sample = rng.integers(len(self.factors), size=n)
        if mode == "mixture":
            h = np.sqrt(0.96) * self.factors[sample] + 0.2 * h

        if transform is not None:
            h = transform(h)

        def scores(w):
            w = norm_cap(w * strength)
            v = np.sqrt(np.maximum(0, 1 - np.sum(w**2, axis=0)))
            return h @ w + rng.standard_normal((n, len(v)), dtype="f") * v

        return HurdleRanks(
            scores(self.presence),
            scores(self.positive),
            self.ldmean + self.ldsd * h[:, 0].astype(float),
            self.table,
        )

    def decoder(self, basis, n, seed=17, mode="mixture", strength=1.0):
        return ConditionalDecoder(basis, self.draw(n, seed, mode, strength), seed)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))
