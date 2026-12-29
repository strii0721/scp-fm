"""Affine single-cell CFM with a full state, projected covariance and isotropic residual."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.sc_fm.nu_condition import predict
from src.nn.scp_fm.response import retention


def normal_equations(a, b, h, t):
    """Row-vector field for (1-t)X + tY. H = E[X.T @ Y]."""
    c = (1 - t) ** 2 * a + t * t * b + t * (1 - t) * (h + h.T)
    v = (1 - t) * (h - a) + t * (b - h.T)
    return c, v


def integrate(a, b, h, steps=16):
    if (
        steps < 1
        or a.shape != b.shape
        or a.shape != h.shape
        or a.shape != (len(a), len(a))
    ):
        raise ValueError("Unexpected coupling")

    def operator(t):
        return np.linalg.solve(*normal_equations(a, b, h, t))

    q = np.eye(len(a))
    for i in range(steps):
        mid = q + (q @ operator(i / steps)) / (2 * steps)
        q = q + (mid @ operator((i + 0.5) / steps)) / steps
    return q


def integerize(abundance, ld, seed):
    """Row-wise stochastic rounding. No cell or gene identities are passed in."""
    if (
        abundance.ndim != 2
        or ld.shape != (len(abundance),)
        or not np.isfinite(ld).all()
        or not np.isfinite(abundance).all()
        or abundance.min() < 0
        or abundance.sum(1).min() <= 0
    ):
        raise ValueError("Infeasible continuous prediction")
    rng = np.random.default_rng(seed)
    total = np.rint(np.exp(ld.clip(0, 15))).astype(int)
    order = rng.permutation(abundance.shape[1])
    values = abundance[:, order].astype(float)
    cdf = np.cumsum(values, axis=1)
    cdf *= total[:, None] / cdf[:, [-1]]
    cdf[:, -1] = total
    cdf += rng.uniform(size=(len(ld), 1))
    out = np.empty_like(abundance, dtype=np.int32)
    out[:, order] = np.diff(np.floor(cdf), axis=1, prepend=0)
    if out.min() < 0 or not np.array_equal(out.sum(1), total):
        raise ArithmeticError("Library total not preserved")
    return out


def split(x, m, axes):
    a = expression(pad(x)).astype(float) - m[:-1]
    q = np.column_stack([a @ axes, np.log(x.sum(1, dtype=float)) - m[-1]])
    return a, q


@dataclass(eq=False)
class CellCFM:
    axes: np.ndarray
    control: np.ndarray
    genes: np.ndarray
    profiles: np.ndarray
    idx: np.ndarray
    shift: np.ndarray
    response: np.ndarray
    beta: np.ndarray
    matrices: np.ndarray
    tail: np.ndarray

    def save(self, dest):
        np.savez(Path(dest), **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))

    def prepare(self, names):
        lut = {t: i for i, t in enumerate(self.genes)}
        if not len(names) or any(k not in lut for k in names):
            raise ValueError("Unmeasured target")
        ids = np.asarray([lut[k] for k in names])
        a = 0.5 * predict(
            None, self.profiles, self.idx, self.response, ids, "profile", "linear", 3.0
        )
        m = self.control[ids]
        d = retention(m, "slope", self.beta) - m
        direct = np.zeros_like(a)
        direct[np.arange(len(a)), ids] = d
        return self.shift + a, direct

    @lru_cache(maxsize=16)
    def operators(self, coupling, pool=False, steps=16):
        if coupling == "translation":
            return np.eye(len(self.matrices[0])), 1.0
        j = {"random": 2, "ot": 3, "independent": 4}[coupling]

        def one(x):
            a, b = x[:2]
            h = x[j] if j < 4 else np.zeros_like(a)
            if pool:
                # Convex mixture with the same pair reversed. Remains PSD.
                a, b, h = (
                    0.75 * a + 0.25 * b,
                    0.25 * a + 0.75 * b,
                    0.75 * h + 0.25 * h.T,
                )
            return integrate(a, b, h, steps)

        return one(self.matrices), one(self.tail[:, None, None])[0, 0]

    def continuous(self, counts, ctx, coupling, pool=False, steps=16, link=False):
        if counts.ndim != 2 or counts.shape[1] != len(self.genes):
            raise ValueError("Use model gene order")
        a, q = split(counts, self.control, self.axes)
        op, res = self.operators(coupling, pool, steps)
        u = q @ op
        d, e = ctx
        y = (
            self.control[:-1]
            + d[:-1]
            + res * a
            + (u[:, :-1] - q[:, :-1] * res) @ self.axes.T
        )
        ld = self.control[-1] + d[-1] + e[-1] + u[:, -1]
        if link:
            # A link in log relative abundance allows multiplicative suppression.
            # Compute it as part of the conditional endpoint, before generic rounding.
            y = np.expm1(y.clip(0, 9.211))
            mu = self.control[:-1]
            r = np.ones_like(mu)
            use = (e[:-1] != 0) & (mu > 0)
            r[use] = np.expm1((mu[use] + e[:-1][use]).clip(0)) / np.expm1(mu[use])
            y *= r
        else:
            y = np.expm1((y + e[:-1]).clip(0, 9.211))
        return y, ld

    def generate(self, counts, ctx, seed, coupling, pool=False, link=False):
        y, ld = self.continuous(counts, ctx, coupling, pool, link=link)
        return integerize(y, ld, seed)
