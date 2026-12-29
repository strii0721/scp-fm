"""Conditional covariance completion after the frozen population transport."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.compact.heterogeneity import Dispersion, completion
from src.nn.scp_fm.augmented import AugmentedFlow


def replace_tail(basis, full, cov):
    """Swap only tail off-diagonals. Both arguments use depth last."""
    if cov.shape != (49, 49) or not np.isfinite(cov).all():
        raise ValueError("Expected a finite 49-by-49 covariance")
    current = basis.moments(full)[1]
    i, j = np.triu_indices(49)
    use = (i >= 7) & (i < j) & (j < 48)
    out = full.astype(float, copy=True)
    out[basis.width + np.flatnonzero(use)] += (cov - current)[i[use], j[use]]
    return out


@dataclass
class AlignedFlow(AugmentedFlow):
    dispersion: Dispersion
    rule: str = "fit_raw_0.5"
    negative: bool = False

    @classmethod
    def wrap(cls, m, dispersion, rule="fit_raw_0.5", negative=False):
        if (
            m.chart.cross.q != 8
            or dispersion.k != 8
            or not np.array_equal(dispersion.corr, m.chart.cross.corr)
        ):
            raise ValueError("Fitted conditional covariance required")
        return cls(
            m.field,
            m.stats,
            m.local_strength,
            m.depth_strength,
            m.residual,
            dispersion,
            rule,
            negative,
        )

    def targets(self, y, fix=True, *, curve=True, margins="model"):
        full, h, s = super().targets(y, fix, curve=curve, margins=margins)
        b = self.field.codec.model.codec
        raw = self.from_coordinates(y)
        j = b.depth_index
        mu = np.r_[raw[j], raw[b.n_mean : j]].astype(float)
        cov = b.basis.moments(full)[1]
        c = np.roll(cov, (1, 1), axis=(0, 1))
        loading = self.dispersion.loadings(mu, c, self.rule)
        if self.negative:
            loading[::2] *= -1
        goal = completion(c, self.dispersion.corr, loading)
        update = replace_tail(b.basis, full, np.roll(goal, (-1, -1), axis=(0, 1)))
        return update, h, s

    def save(self, path):
        super().save(path)
        np.savez(
            Path(path) / "dispersion.npz",
            **vars(self.dispersion),
            rule=self.rule,
            negative=self.negative,
        )

    @classmethod
    def load(cls, path):
        m = AugmentedFlow.load(path)
        with np.load(Path(path) / "dispersion.npz") as f:
            op = Dispersion(**{k: f[k] for k in Dispersion.__dataclass_fields__})
            return cls.wrap(m, op, str(f["rule"]), bool(f["negative"]))
