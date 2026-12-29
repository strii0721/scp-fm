"""Integer population summaries and transport conditional on an empirical noise template."""

import numpy as np


def expression(c):
    if c.ndim != 2 or c.dtype.kind not in "ui" or np.any(c < 0):
        raise ValueError("Expected cells by nonnegative counts with one outside bin")
    depth = c.sum(1, dtype=np.float64)
    if not np.all(depth > 0):
        raise ValueError("Empty library")
    return np.log1p(c[:, :-1] * (10000 / depth[:, None])).astype("f")


def encode(c):
    x = expression(c)
    ld = np.log(c.sum(1, dtype=float))
    # Three additive gene fields and two scalar depth fields.
    return np.concatenate(
        [
            x.mean(0, dtype=float),
            (x > 0).mean(0),
            np.mean(x * x, 0, dtype=float),
            [ld.mean(), np.mean(ld * ld)],
        ]
    ).astype("f")


def project(z):
    m, p, m2 = np.split(z[..., :-2], 3, axis=-1)
    m = m.clip(0, 9.211)
    p = np.maximum(p.clip(0, 1), m / 9.211)
    m2 = np.minimum(np.maximum(m2, m * m / np.maximum(p, 1e-9)), 9.211 * m)
    ld = z[..., -2].clip(1, 15)
    return np.concatenate(
        [m, p, m2, ld[..., None], np.clip(z[..., -1], ld * ld, ld * ld + 2)[..., None]],
        -1,
    )


class Template:
    """A draw from a control reference bank. No target labels or target cells needed."""

    def __init__(self, c, seed=0):
        self.c = c
        self.x = expression(c).astype(float)
        self.z = encode(c)
        self.ld = np.log(c.sum(1, dtype=float))
        self.n = len(c)
        rng = np.random.default_rng(seed)
        # Independent tie breaking among zeros, with library size affecting detection.
        t = rng.random(self.x.shape) * np.exp(0.4 * (self.ld - self.ld.mean())[:, None])
        self.order = np.argsort(
            np.where(self.x > 0, self.x, -1 / (t + 0.0001)), axis=0, kind="stable"
        )
        self.sorted = np.take_along_axis(self.x, self.order, axis=0)
        self.g = np.arange(self.x.shape[1])
        self.fallback = np.linspace(0.1, 1.0, self.n)[:, None]

    def decode(self, z):
        if z.shape != self.z.shape or not np.isfinite(z).all():
            raise ValueError("Expected one finite endpoint")
        z = project(z.astype(float))
        m, p, m2 = np.split(z[:-2], 3)
        n = self.n
        keep = np.rint(n * p).clip(0, n).astype(int)
        rows = np.arange(n)[:, None]
        active = rows >= n - keep
        k = keep.clip(1)
        positive = m * n / k
        spread = np.sqrt(np.maximum(0, m2 * n / k - positive**2))
        y = self.sorted * active
        y -= active * (y.sum(0) / k)
        sd = np.sqrt((y * y).sum(0) / k)
        missing = sd < 1e-8
        base = self.fallback * active[:, missing]
        base -= active[:, missing] * (base.sum(0) / k[missing])
        y[:, missing] = base
        sd[missing] = np.sqrt((base * base).sum(0) / k[missing])
        vals = (y * (spread / np.maximum(sd, 1e-10)) + positive).clip(0, 9.211) * active
        a = np.empty_like(vals)
        np.put_along_axis(a, self.order, vals, axis=0)
        ld = (self.ld - self.ld.mean()) * (
            np.sqrt(max(0, z[-1] - z[-2] ** 2)) / max(self.ld.std(), 1e-8)
        ) + z[-2]
        depth = np.exp(ld.clip(1, 15)).round().astype(np.int64)
        rate = np.expm1(a) * 0.0001
        raw = np.maximum(np.rint(rate * depth[:, None]), a > 0).astype(np.int64)
        extra = np.maximum(0, depth - raw.sum(1))
        return np.column_stack((raw, extra)).astype(np.int32)


def sample(c, n, rng):
    return c[rng.integers(len(c), size=n)]
