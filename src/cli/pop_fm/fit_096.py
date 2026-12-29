"""Fit the rank, mean velocity and covariance transport without test responses."""

import numpy as np

from src.nn.pop_fm.beta.cross_moments.flow import (
    Chart,
    PopulationFlow,
    centered_flow,
    kernel,
    shift_depth,
)

ranks = [8, 16, 32, 64, 128]


def solve_one(
    fit, draws, sizes, controls, base, val, idx, idxv, cond, condv, g, candidates=ranks
):
    avg = fit.mean(0, dtype=float).astype("f")
    fit = fit.copy()
    draws = draws.copy()
    val = val.copy()
    ratios = []
    for j in range(3):
        ia = np.flatnonzero(idx >= 0)
        iv = np.flatnonzero(idxv >= 0)
        k = g * j + idx[ia]
        kv = g * j + idxv[iv]
        x = base[k]
        ratios.append(np.clip(x @ fit[ia, k] / max(x @ x, 1e-10), 0, 1))
        fit[ia, k] = avg[k]
        draws[ia, :, k] = avg[k, None]
        val[iv, kv] = avg[kv]
    chart = Chart.fit(base, avg, fit, draws, sizes, g, candidates[-1])
    mu = chart.encode(avg)
    true = chart.encode(val) - mu
    total = np.sum((shift_depth(val - avg, g, chart.log_depth) * chart.scale) ** 2)
    energy = [float(np.sum(true[:, :r] ** 2) / total) for r in candidates]
    rank = next(
        r for r, e in zip(candidates, energy, strict=True) if e >= 0.9 * energy[-1]
    )
    chart = chart.truncate(rank)
    mu = mu[:rank]
    truth = true[:, :rank]
    yy = chart.encode(fit) - mu
    grid = []
    for kind in ["linear", "poly", "rbf"]:
        gram = kernel(cond, cond, kind)
        kv = kernel(condv, cond, kind)
        for penalty in [0.3, 1.0, 3.0, 10.0]:
            coef = np.linalg.solve(gram + np.eye(len(cond)) * penalty, yy)
            pred = kv @ coef
            for factor in [0.0, 0.25, 0.5, 1.0]:
                z = factor * pred
                gain = float(np.sum(2 * z * truth - z * z) / total)
                grid.append((gain, kind, penalty, factor))
    gain, kind, penalty, factor = max(grid)
    coef = factor * np.linalg.solve(
        kernel(cond, cond, kind) + np.eye(len(cond)) * penalty, yy
    )
    raw0 = chart.encode(controls)
    noise = chart.encode(draws) - chart.encode(fit)[:, None]
    raw1 = noise.reshape(-1, rank)
    c0, c1 = [np.cov(v.T, ddof=1) for v in [raw0, raw1]]
    # Use diagonal regularization only for numerical support of the empirical laws.
    c0, c1 = [a + np.eye(rank) * np.trace(a) / rank * 1e-4 for a in [c0, c1]]
    m = centered_flow(c0, c1, 16)
    err = float(np.linalg.norm(m.T @ c0 @ m - c1) / np.linalg.norm(c1))
    f = PopulationFlow(chart, mu, cond, coef, kind, np.array(ratios), m)
    d = dict(
        energy=energy,
        candidates=candidates,
        rank=rank,
        penalty=penalty,
        kind=kind,
        factor=factor,
        gain=gain,
        ratio=np.array(ratios).tolist(),
        error=err,
        grid=sorted(grid, reverse=True),
    )
    return f, d, c0, c1
