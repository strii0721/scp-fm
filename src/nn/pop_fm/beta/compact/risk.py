"""Allocate linear measurements by marginal risk without intervention labels."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from src.nn.pop_fm.beta.allocation import rank_genes
from src.nn.pop_fm.beta.allocation.allocation import RANKS, Allocated, optimum


def scalar(u, f, s):
    """Projected estimate with a null, downshift, and broad-shift prior."""
    if f == 0:
        return np.zeros_like(u)
    if f == 1:
        return u

    # Single support approximation. Alternative likelihoods integrate out
    # shift size. All source residuals have unit variance under the decoder.
    def component(mu, var, rate):
        scale = 1 + f * var
        e = u - np.sqrt(f) * mu
        v = mu + np.sqrt(f) * var * e / scale
        return v, np.log(rate / (1 - 64 * (1 / 12000 + 1 / 4000))) + 0.5 * (
            u * u - e * e / scale - np.log(scale)
        )

    v, a = component(-0.90 * s, 1 + (0.14 * s) ** 2, 1 / 12000)
    w, b = component(0.0, 36.0, 1 / 4000)
    h = np.maximum(0.0, np.maximum(a, b))
    p = np.exp(a - h)
    q = np.exp(b - h)
    return np.sqrt(f) * u + (1 - f) * (v * p + w * q) / (np.exp(-h) + p + q)


def moments(f, s, shift, sd, nodes, weights):
    # r ~ N(shift*s,sd²), u=sqrt(f)*r+sqrt(1-f)*eta, eta~N(0,1).
    # Integrate over u only, using the conditional normal residual analytically.
    v = sd**2
    d = 1 - f + f * v
    u = np.sqrt(f) * shift * s[:, None] + np.sqrt(d) * nodes
    m = shift * s[:, None] + np.sqrt(f) * v / np.sqrt(d) * nodes
    variance = v * (1 - f) / d
    error = scalar(u, f, s[:, None]) - m
    t = error**2
    return np.stack(
        [
            (t + variance) @ weights,
            (t * t + 6 * variance * t + 3 * variance**2) @ weights,
        ],
        axis=-1,
    )


@lru_cache(maxsize=4)
def table(steps=512, degree=64):
    grid = np.geomspace(1e-4, 1e3, steps)
    nodes, w = np.polynomial.hermite.hermgauss(degree)
    u = np.sqrt(2) * nodes
    w = w / np.sqrt(np.pi)
    result = []
    for rank in RANKS:
        f = float(rank) / 64.0
        typical = moments(f, grid, 0.0, 1.0, u, w)
        variants = [
            (-0.45, 0.80, 0.17),
            (-0.80, 0.55, 0.32),
            (-0.97, 0.30, 0.31),
            (0.50, 1.15, 0.12),
            (1.0, 1.35, 0.08),
        ]
        changed = sum(
            weight * moments(f, grid, delta, sd, u, w) for delta, sd, weight in variants
        )
        result.append(np.column_stack([typical[:, 0], changed]))
    return grid, np.stack(result, axis=1)


def order_for(b, name):
    if name == "blend":
        return rank_genes(b, "blend")
    if name == "snr":
        v = b.avg.astype(float) / b.noise
        sorted_ids = np.argsort(-v, kind="stable")
        # Mix within neighbors of similar signal-to-noise ratio.
        rng = np.random.default_rng(17202)
        for j in range(0, len(v), 256):
            rng.shuffle(sorted_ids[j : j + 256])
        return np.r_[sorted_ids, np.arange(len(v), len(b.order))]
    raise ValueError("Unexpected grouping")


def risk_table(b, name):
    grid, t = table()
    n = len(b.avg) // 64
    order = order_for(b, name)[: n * 64]
    q = b.noise[order]
    strength = b.avg[order] / q
    by_rank = []
    for i in range(len(RANKS)):
        by_rank.append(
            np.stack(
                [
                    np.interp(strength, grid, t[:, i, k]) * q**e
                    for k, e in enumerate([2, 2, 4])
                ],
                axis=1,
            )
        )
    result = np.stack(by_rank, axis=1).reshape(n, 64, len(RANKS), 3).mean(1)
    # Normalize all three objectives to an identical error at the old
    # medium coverage. Zero coverage is dominated by a few highly expressed
    # genes whose changes are easily recovered even at small positive ranks.
    scale = result[:, np.flatnonzero(RANKS == 16)[0]].mean(0)
    return result / scale.clip(1.0e-16)


def risk_codec(b, cost, width, name, weights):
    weights = np.asarray(weights)
    if (
        weights.shape != (3,)
        or not np.isfinite(weights).all()
        or min(weights) < 0
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("Invalid risk weights")
    a = optimum(cost @ weights, width)
    c = Allocated.build(b, "blend", a, True)
    order = order_for(b, name)
    perm = np.argsort(-a, kind="stable")
    j = len(perm) * 64
    return replace(
        c,
        strategy="pair",
        order=np.r_[order[:j].reshape(-1, 64)[perm].ravel(), order[j:]],
    )
