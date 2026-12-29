"""Linear measurements of gene innovations with a constrained, target-blind inverse.

The mean is decomposed into the shared location, observed PCA / response
coordinates, and an orthogonal residual. The correction lives in the null
space of the residual measurements and is identifiable from the code alone.
"""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from src.nn.pop_fm.beta.sparse import frame, posterior
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive, recover


def rank_genes(b, method):
    """Abundance and sampling variance use training controls only."""
    mu = b.avg.astype(float).clip(1e-8)
    sd = b.noise.astype(float)
    if method == "original":
        return b.order.copy()
    if method == "abundance":
        score = mu
    elif method == "noise":
        score = sd
    elif method == "blend":
        score = sd * mu**0.25
    else:
        raise ValueError("Unknown ranking")
    ix = np.argsort(-score, kind="stable")
    rng = np.random.default_rng(13801)
    for j in range(0, len(ix), 256):
        rng.shuffle(ix[j : j + 256])
    return np.r_[ix, np.arange(len(ix), len(b.order))]


@dataclass(frozen=True)
class Constrained(Adaptive):
    enforce: bool = True

    @classmethod
    def make(cls, b, layout, order="blend", strategy="posterior", enforce=True):
        exact, split, limit, upper, lower = layout
        if (
            not 0 <= exact <= split <= limit <= len(b.avg)
            or any(i % 64 for i in [exact, split, limit])
            or not 0 <= upper <= 64
            or not 0 <= lower <= 64
            or not b.orthogonal
            or strategy not in ("linear", "posterior", "multi")
        ):
            raise ValueError("Invalid block parameters")
        return cls(
            b.ref,
            rank_genes(b, order),
            b.noise,
            split,
            frame(upper, 12301, 64),
            frame(lower, 12302, 64),
            exact,
            True,
            b.intercept,
            strategy,
            b.extra,
            limit,
            enforce,
        )

    @property
    def directions(self):
        return np.column_stack([self.basis.axes, self.extra])

    def unobserved(self, v):
        """Apply I-W.T@W on standardized residuals in the original gene order."""
        if v.ndim != 2 or v.shape[1] != len(self.avg):
            raise ValueError("Expected a table of standardized residuals")
        z = v.copy()
        z[:, self.order[: self.exact]] = 0
        for low, high, w in self.sections:
            ix = self.order[low:high]
            if len(ix) and len(w):
                y = v[:, ix].reshape(len(v), -1, 64)
                z[:, ix] -= ((y @ w.T) @ w).reshape(len(v), -1)
        return z

    @cached_property
    def correction(self):
        # If P projects to ker(W), the minimum-norm change that makes the
        # unstandardized residual orthogonal to C is -P D C (C' D P D C)^+ C' D s.
        d = self.noise[:, None]
        c = self.directions
        q = self.unobserved((d * c).T).T
        g = q.T @ q
        return (np.linalg.pinv(g, hermitian=True, rcond=1e-9) @ q.T) * d.T

    def base_value(self, z):
        k = self.extra.shape[1]
        return (
            self.predict(z[..., self.n_mean : self.depth_index], None)
            + z[..., :k].astype(float) @ self.extra.T
        )

    def estimate(self, z, base, correct=True):
        strategy = self.strategy if correct else "linear"
        if strategy.startswith("sparse_"):
            from src.nn.pop_fm.beta.compact.sparse_mean import estimate

            return estimate(self, z, base, strategy.removeprefix("sparse_"))
        k = self.extra.shape[1]
        bg = self.standardized(base)
        r = np.zeros_like(bg)
        start = k + self.exact
        r[..., : self.exact] = z[..., k:start]
        for lo, hi, w in self.sections:
            count = (hi - lo) // 64
            if not count or not len(w):
                continue
            end = start + count * len(w)
            y = z[..., start:end].reshape(*z.shape[:-1], count, len(w)).astype(float)
            h = bg[..., lo:hi].reshape(*z.shape[:-1], count, 64)
            if strategy == "multi":
                x = recover(y, w, h)
            elif strategy in ("pair", "boosted_pair", "all_pairs"):
                from src.nn.pop_fm.beta.allocation.pairs import recover_pairs

                x = recover_pairs(
                    y,
                    w,
                    h,
                    threshold=0 if strategy == "all_pairs" else 3.8,
                    boost=3 if strategy == "boosted_pair" else 1,
                )
            elif strategy == "posterior":
                x = posterior(y, w, h)
            elif strategy == "linear":
                x = y @ w
            else:
                raise ValueError("Unknown inverse")
            r[..., lo:hi] = x.reshape(*z.shape[:-1], hi - lo)
            start = end
        if start != self.n_mean:
            raise ValueError("Conflicting coordinate layout")
        v = np.empty_like(r)
        v[..., self.order] = r
        return v[..., : len(self.avg)] * self.noise

    def restore_mean(self, z, correct=True, clip=True):
        if z.shape[-1] != self.width or not np.isfinite(z).all():
            raise ValueError("Invalid group code")
        b = self.base_value(z)
        e = self.estimate(z, b, correct)
        if self.enforce:
            e -= (e @ self.directions) @ self.correction
        a = b + e
        return a.clip(0, 9.211) if clip else a

    def save(self, path):
        # Cached products are deterministic and should never be serialized.
        np.savez(
            path,
            **{k: getattr(self, k) for k in self.__dataclass_fields__ if k != "ref"},
        )

    @classmethod
    def load(cls, path, ref):
        obj = super().load(path, ref)
        return replace(obj, enforce=bool(obj.enforce))
