"""Fit alternate local-feature dictionaries without changing any low-order measurements."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from src.nn.pop_fm.beta.compact import LocalProjection
from src.nn.pop_fm.beta.compact.matching import Dictionary
from src.nn.scp_fm.augmented import AugmentedFlow


class MatchedFlow(AugmentedFlow):
    stats_type = Dictionary

    def lift(self, y, fix=True):
        # All dictionary families use the same constrained cloud fit. This
        # avoids the local-only moment repair imposed on the reference model.
        return super().lift(y, fix=False)

    def objective(self, projected):
        return replace(self, stats=replace(self.stats, projected=bool(projected)))


def training_tables(basis, stats, bg, x, tr, workers):
    """Compute new features on the same cells as the old additive moments."""
    sizes = tr["sizes"]
    edges = np.r_[0, np.cumsum(sizes)]
    seed = int(tr["seed"])
    if edges[-1] != len(x):
        raise ValueError("Expected all training groups")

    def vectors(v):
        return np.stack([s.vector(v) for s in stats])

    def controls(i):
        rng = np.random.default_rng([seed, 3, i])
        c = bg[rng.integers(len(bg), size=128)]
        return vectors(stats[0].project(c, basis))

    def group(i):
        rng = np.random.default_rng([seed, 2, i])
        a = x[edges[i] : edges[i + 1]]
        u = np.vstack(
            [stats[0].project(a[j : j + 512], basis) for j in range(0, len(a), 512)]
        )
        return np.stack(
            [vectors(u)]
            + [
                vectors(u[rng.integers(len(a), size=128)])
                for _ in range(tr["full"].shape[1] - 1)
            ]
        )

    with ThreadPoolExecutor(workers) as pool:
        control = np.stack(list(pool.map(controls, range(len(tr["controls"]))))).astype(
            "f"
        )
        target = np.stack(list(pool.map(group, range(len(sizes))))).astype("f")
    return {
        s.family: dict(high=target[:, :, j].copy(), hc=control[:, j].copy())
        for j, s in enumerate(stats)
    }


def fit_alternate(prof, tr, profile_data, curve, stats, rank):
    u = prof.field.codec
    b = u.model.codec
    main = u.model.cross.take(b.take(tr["full"]))
    # Compute the reference on whole conditions and all training draws, before projection.
    temp = replace(prof, stats=stats)
    residual = tr["high"][..., 32:] - temp.chart.core.reference(main)
    axes = LocalProjection.fit(residual.reshape(-1, 224), rank).axes
    if stats.family == "soft" and rank == 128:
        # Reuse the signs and ordering of the previously fitted basis after verifying its span.
        original = u.hist.axes
        np.testing.assert_allclose(axes @ axes.T, original @ original.T, atol=5.0e-4)
        axes = original
    op = replace(stats, retained=axes)
    codec = replace(u, hist=replace(u.hist, axes=axes))
    m = replace(prof, field=replace(prof.field, codec=codec), stats=op)
    return MatchedFlow.fit_from(m, tr, profile_data, curve)
