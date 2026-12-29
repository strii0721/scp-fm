"""Estimate response axes on training conditions and distribute the residual budget by abundance."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.projection import inverse
from src.nn.pop_fm.beta.sparse import SparseCodec, frame


def response_axes(b, baseline, means, targets, count=96):
    if count == 0:
        return np.empty((len(baseline), 0))
    if not 0 < count < len(targets):
        raise ValueError("Need more training conditions than shared axes")
    y = means.astype(float) - baseline
    y[np.arange(len(y)), targets] = 0
    A = b.basis.axes.astype(float)
    y -= (y @ A) @ A.T
    y /= np.linalg.norm(y, axis=1, keepdims=True).clip(1e-8)
    u = np.linalg.eigh(y @ y.T)[1][:, -1 : -count - 1 : -1]
    return np.linalg.qr(y.T @ u, mode="reduced")[0]


def recover(z, w, expected, steps=4):
    """Sparse pursuit, restricted refit and a projection onto the measurement null space."""
    n = w.shape[1]
    k = len(w)
    a = z.reshape(-1, k).astype(float)
    expected = expected.reshape(-1, n)
    frac = k / n
    scores = (a @ w) / np.sqrt(frac)
    active = np.flatnonzero(np.max(abs(scores), axis=1) > 4.0)
    out = scores * np.sqrt(frac)
    if not len(active):
        return out.reshape(*z.shape[:-1], n)
    obs = a[active]
    base = expected[active].clip(0)
    r = obs.copy()
    change = np.zeros_like(base)
    ok = np.ones(len(active), dtype=bool)
    rows = np.arange(len(active))
    for _ in range(min(steps, k // 2)):
        matched = (r @ w) / np.sqrt(frac)
        j = np.argmax(abs(matched), axis=1)
        v = matched[rows, j]
        strength = np.clip((abs(v) - 4.0) / 1.8, 0.0, 1.0)
        ok &= (strength > 0) & (change[rows, j] == 0)
        if not np.any(ok):
            break
        # Estimate a near-zero response more precisely when supported by the data.
        mean = base[rows, j]
        guess = -0.92 * mean
        variance = 1.0 + (0.08 * mean) ** 2
        distance = (v - np.sqrt(frac) * guess) / np.sqrt(1 + frac * variance)
        gate = np.exp(-0.25 * distance**2)
        unconstrained = v / np.sqrt(frac)
        estimate = unconstrained + (guess - unconstrained) * gate / (
            1 + frac * variance
        )
        d = np.where(ok, estimate * strength, 0.0)
        change[rows, j] += d
        r -= d[:, None] * w[:, j].T
    # Refit collisions, leaving singleton estimates unchanged.
    multiple = np.flatnonzero((change != 0).sum(1) > 1)
    if len(multiple):
        x = change[multiple]
        mask = x != 0
        for _ in range(4):
            residual = obs[multiple] - x @ w.T
            x += 0.60 * ((residual @ w) / frac) * mask
        change[multiple] = x
    out[active] += change - (change @ w.T) @ w
    return out.reshape(*z.shape[:-1], n)


@dataclass(frozen=True)
class Adaptive(SparseCodec):
    extra: np.ndarray | None = None
    limit: int = 10240

    @property
    def sections(self):
        return [
            (self.exact, self.split, self.upper),
            (self.split, self.limit, self.lower),
        ]

    @property
    def n_mean(self):
        return self.extra.shape[1] + super().n_mean

    @classmethod
    def make(cls, b, baseline, axes, exact, r1, r2, limit=10240, split=4096):
        if any(
            i % 64 for i in [exact, limit, split]
        ) or not 0 <= exact <= split <= limit <= len(b.avg):
            raise ValueError("Expected aligned abundance groups")
        init = SparseCodec.make(b, baseline, 0, 8, n=64)
        return cls(
            b.ref,
            b.order,
            b.noise,
            split,
            frame(r1, 12301, 64),
            frame(r2, 12302, 64),
            exact,
            True,
            init.intercept,
            "multi",
            np.ascontiguousarray(axes),
            limit,
        )

    def project(self, residual):
        t = residual @ self.extra
        u = residual - t @ self.extra.T
        return np.concatenate((t, super().project(u)), axis=-1)

    def restore_mean(self, z, correct=True, clip=True):
        if z.shape[-1] != self.width or not np.isfinite(z).all():
            raise ValueError("Invalid group code")
        k = self.extra.shape[1]
        m = (
            self.predict(z[..., self.n_mean : self.depth_index], None)
            + z[..., :k].astype(float) @ self.extra.T
        )
        bg = self.standardized(m)
        r = np.zeros_like(bg)
        r[..., : self.exact] = z[..., k : k + self.exact]
        start = k + self.exact
        for lo, hi, w in self.sections:
            count = (hi - lo) // 64
            end = start + count * len(w)
            y = z[..., start:end].reshape(*z.shape[:-1], count, len(w)).astype(float)
            if correct and self.strategy == "multi":
                x = recover(y, w, bg[..., lo:hi].reshape(*z.shape[:-1], count, 64))
            else:
                x = inverse(y, w, correct)
            r[..., lo:hi] = x.reshape(*z.shape[:-1], hi - lo)
            start = end
        value = np.empty_like(r)
        value[..., self.order] = r
        a = m + value[..., : len(self.avg)] * self.noise
        return a.clip(0, 9.211) if clip else a

    @classmethod
    def load(cls, path, ref):
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
        for k in ("split", "exact", "limit"):
            d[k] = int(d[k])
        d.update(orthogonal=bool(d["orthogonal"]), strategy=str(d["strategy"]))
        return cls(ref, **d)
