"""Orthogonal mixing of same-density blocks and sparse innovation pursuit."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np

from src.nn.pop_fm.beta.compact.sparse_mean import robust_scale
from src.nn.pop_fm.beta.allocation.allocation import RANKS, Allocated
from src.nn.pop_fm.beta.allocation.pairs import recover_pairs
from src.nn.pop_fm.beta.sparse import frame, posterior

settings = {"shuffle": (1, "pair"), "local": (0, "fit")}
settings.update(
    {
        f"w{k}_{name}": (k, name)
        for k in (2, 4, 8)
        for name in ("one", "fit", "adaptive")
    }
)


@lru_cache(maxsize=48)
def operator(rank, n):
    """The 1st Walsh column suffices to assess coherence for all pairs."""
    if n == 64:
        return frame(rank, 14002, n)
    if n not in (128, 256, 512) or not 0 < rank < n:
        raise ValueError("Unknown frame")
    rng = np.random.default_rng(14002)
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    best = None
    for _ in range(128):
        index = rng.choice(n, rank, replace=False)
        a = h[index]
        score = np.bincount(abs(a[:, 1:].sum(0)).astype(int), minlength=rank + 1)[
            ::-1
        ].tolist()
        if best is None or score < best:
            best = score
            rows = a
    return rows * rng.choice([-1.0, 1.0], n) / np.sqrt(n)


def pursue(z, w, prior, max_active=10, threshold=4.6):
    """Approximate the sparse prior by forward selection and restricted refits.

    With known support the Gaussian posterior mean of the shifted coordinates
    comes from a small linear solve. At termination integrate the remaining
    singleton support uncertainty and put the update in the row null space.
    """
    k, n = w.shape
    if z.shape[-1] != k or not 0 < k < n or prior.shape != (*z.shape[:-1], n):
        raise ValueError("Mismatched sparse measurement")
    a = z.reshape(-1, k).astype(float, copy=False)
    expected = prior.reshape(-1, n).astype(float, copy=False)
    x = a @ w
    out = posterior(a, w, expected)
    f = k / n
    active = np.flatnonzero(np.max(abs(x), axis=1) > threshold * np.sqrt(f))
    ix = np.zeros((len(active), 0), int)
    coef = np.zeros((len(active), 0))
    for step in range(min(max_active, k // 2)):
        if not len(active):
            break
        signal = x[active].copy()
        if step:
            signal -= (np.einsum("bi,bik->bk", coef, w.T[ix])) @ w
            np.put_along_axis(signal, ix, 0.0, axis=1)
        j = np.argmax(abs(signal), axis=1)
        v = np.take_along_axis(signal, j[:, None], axis=1).ravel()
        keep = abs(v) > threshold * np.sqrt(f)
        active = active[keep]
        if not len(active):
            break
        ix = np.column_stack([ix[keep], j[keep]])
        g = w.T[ix]
        gram = g @ g.transpose(0, 2, 1)
        h = expected[active[:, None], ix].clip(0.0)
        u = x[active[:, None], ix]
        # Fit a broadly distributed innovation, then refine using the
        # suppression prior if supported by the fitted negative amplitude.
        eye = np.eye(step + 1)
        start = np.linalg.solve(gram + eye / 10000, u[..., None])[..., 0]
        narrow = (start < 0) & (abs(start + 0.9 * h) < np.sqrt(1 + (0.30 * h) ** 2))
        loc = np.where(narrow, -0.9 * h, 0.0)
        prec = np.where(narrow, 1 / (1 + (0.14 * h) ** 2), 1 / 36)
        coef = np.linalg.solve(
            gram + prec[..., None] * eye, (u + loc * prec)[..., None]
        )[..., 0]
        delta = np.zeros((len(active), n))
        np.put_along_axis(delta, ix, coef, axis=-1)
        residual = a[active] - np.einsum("bi,bik->bk", coef, g)
        out[active] = delta + posterior(residual, w, expected[active])
    return out.reshape(prior.shape)


@dataclass(frozen=True)
class Mixed(Allocated):
    group: int = 1

    @classmethod
    def make(cls, b, key):
        m, strategy = settings[key]
        order = b.order.copy()
        if m:
            rng = np.random.default_rng(22800)
            for lo, hi, _ in b.sections:
                rng.shuffle(order[lo:hi])
        return cls(
            **{
                k: getattr(b, k)
                for k in Allocated.__dataclass_fields__
                if k not in ("order", "strategy")
            },
            order=order,
            strategy=strategy,
            group=max(1, m),
        )

    @cached_property
    def sections(self):
        start = self.exact
        rows = []
        for rank in RANKS[-2:0:-1]:
            count = int((self.ranks == rank).sum())
            size = int(self.group)
            while count:
                if size < 1:
                    raise ValueError("Incompatible allocation")
                blocks = count // size
                if blocks:
                    end = start + blocks * size * 64
                    w = operator(int(rank) * size, size * 64)
                    rows.append((start, end, w))
                    start = end
                    count -= blocks * size
                size //= 2
        if start != self.limit:
            raise ValueError("Wrong support")
        return rows

    def unobserved(self, v):
        if v.ndim != 2 or v.shape[1] != len(self.avg):
            raise ValueError("Unexpected residuals")
        z = v.copy()
        z[:, self.order[: self.exact]] = 0
        for lo, hi, w in self.sections:
            ix = self.order[lo:hi]
            a = v[:, ix].reshape(-1, w.shape[1])
            z[:, ix] -= ((a @ w.T) @ w).reshape(len(v), -1)
        return z

    def estimate(self, z, base, correct=True):
        mode = self.strategy if correct else "linear"
        k = self.extra.shape[1]
        raw = z[..., k : self.n_mean].reshape(-1, self.n_mean - k).astype(float)
        bg = self.standardized(base).reshape(len(raw), -1)
        r = np.zeros_like(bg)
        r[:, : self.exact] = raw[:, : self.exact]
        factor = (
            robust_scale(raw[:, self.exact :])[:, None, :]
            if mode == "adaptive"
            else 1.0
        )
        pos = self.exact
        for lo, hi, w in self.sections:
            n = w.shape[1]
            blocks = (hi - lo) // n
            v = raw[:, pos : pos + blocks * len(w)].reshape(len(raw), blocks, -1)
            q = bg[:, lo:hi].reshape(len(raw), blocks, n)
            pos += blocks * len(w)
            if mode == "linear":
                y = v @ w
            elif mode == "pair" and n == 64:
                y = recover_pairs(v, w, q)
            elif mode == "one":
                y = posterior(v, w, q)
            elif mode in ("fit", "adaptive"):
                y = pursue(v / factor, w, q / factor) * factor
            else:
                raise ValueError("Unknown readout")
            r[:, lo:hi] = y.reshape(len(raw), -1)
        if pos != self.n_mean - k:
            raise ArithmeticError("Invalid split")
        u = np.empty_like(r)
        u[:, self.order] = r
        return u[:, : len(self.avg)].reshape(base.shape) * self.noise
