"""Read marginal counts along a shared, library-aware control curve."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.compact.moments import enforce


def single(ld):
    return np.log1p(10000 * np.exp(-np.clip(ld, 1.0, 15.0)))


def gate(x):
    q = np.clip(x, 0.0, 1.0)
    return q * q * (3 - 2 * q)


@dataclass(frozen=True)
class Curve:
    mean: np.ndarray
    noise: np.ndarray
    probability: np.ndarray
    variance: np.ndarray
    depth: float
    knots: np.ndarray
    p_factor: np.ndarray
    v_factor: np.ndarray

    def __post_init__(self):
        if (
            len(self.knots) < 2
            or np.any(np.diff(self.knots) <= 0)
            or not all(np.isfinite(x).all() for x in vars(self).values())
            or self.knots.shape != self.p_factor.shape
            or self.knots.shape != self.v_factor.shape
            or self.mean.ndim != 1
            or min(self.mean) < 0
            or min(self.noise) <= 0
            or not all(
                u.shape == self.mean.shape
                for u in [self.probability, self.variance, self.noise]
            )
        ):
            raise ValueError("Invalid shared response curves")

    @classmethod
    def fit(cls, x, g):
        if (
            x.ndim != 2
            or x.shape[1] < g * 3 + 2
            or len(x) < 2
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected control summaries")
        y = x.mean(0, dtype=float)
        mean = y[:g]
        noise = x[:, :g].std(0, dtype=float).clip(1.0e-7)
        p = y[g : 2 * g]
        v = (y[2 * g : 3 * g] - mean**2).clip(0)
        ld = y[3 * g]
        w = single(ld)
        t = mean / w
        knots = []
        z = np.log(t.clip(1.0e-8))
        bins = np.rint(z / 0.18).astype(int)
        for key in np.unique(bins):
            ix = (bins == key) & (t > 0)
            if ix.sum() < 8:
                continue
            knots.append(
                (
                    np.median(z[ix]),
                    np.median(p[ix] / -np.expm1(-t[ix])),
                    np.median(v[ix] / (mean[ix] * w)),
                )
            )
        if len(knots) < 2:
            raise ValueError("Insufficient marginal observations")
        return cls(mean, noise, p, v, float(ld), *np.asarray(knots).T)

    def values(self, m, w, empirical):
        t = m / w
        z = np.log(t.clip(1.0e-8))
        p = -np.expm1(-t)
        v = m * w
        if empirical:
            p *= np.interp(z, self.knots, self.p_factor)
            v *= np.interp(z, self.knots, self.v_factor)
        else:
            v /= (1.0 + m) ** 2
        return p.clip(0, 1), v

    def candidate(self, x, kind):
        g = len(self.mean)
        if (
            x.shape[-1] < 3 * g + 2
            or not np.isfinite(x).all()
            or kind not in ("analytic", "shared", "moving")
        ):
            raise ValueError("Invalid curve request")
        m = x[..., :g].astype(float)
        w = single(x[..., 3 * g, None].astype(float))
        t = m / w
        p, v = self.values(m, w, kind != "analytic")
        if kind == "moving":
            a, b = self.values(self.mean, single(self.depth), True)
            # Transfer some gene-specific excess in the active part of each curve.
            u = self.mean / single(self.depth)
            p += (self.probability - a) * np.minimum(
                1.0, (t / (1 + t)) / (u / (1 + u)).clip(1.0e-8)
            )
            v += (self.variance - b) * np.minimum(1.0, m / self.mean.clip(1.0e-8))
        return enforce(m, p, v + m * m)

    def weight(self, x, setting):
        m = x[..., : len(self.mean)].astype(float)
        if setting == "all":
            return 1.0
        k = single(self.depth) / 128.0
        shift = abs(np.log((m + k) / (self.mean + k)))
        z = abs(m - self.mean) / self.noise
        if setting == "relative":
            return gate((shift - 0.25) / 0.75)
        if setting == "sigma":
            return gate((z - 2) / 3)
        if setting == "both":
            return gate((shift - 0.12) / 0.5) * gate((z - 1.5) / 2.5)
        if setting == "large":
            return gate((shift - 0.5) / 0.5) * gate((z - 3) / 3.0)
        raise ValueError("Unknown transition")

    def apply(self, x, kind, setting, *, candidate=None):
        y = x.astype(float, copy=True)
        if kind == "base":
            return y
        g = len(self.mean)
        a, b = self.candidate(y, kind) if candidate is None else candidate
        w = self.weight(y, setting)
        for i, v in enumerate([a, b], 1):
            y[..., i * g : (i + 1) * g] += w * (v - y[..., i * g : (i + 1) * g])
        return y

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**{k: (v.item() if v.ndim == 0 else v) for k, v in f.items()})
