"""Coordinate interface between a group code, individual factors and integer ranks."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.composition import grid
from src.nn.pop_fm.beta.coordinates import probabilities


def values(basis, x):
    """Physical per-cell features, used only for fitting and auditing."""
    return np.column_stack(
        [np.log(x.sum(1, dtype=float)), (x > 0).mean(1), basis.projected(pad(x))]
    )


@dataclass(frozen=True)
class FactorMap:
    center: np.ndarray
    matrix: np.ndarray

    @classmethod
    def fit(cls, points, factors):
        if (
            points.ndim != 2
            or points.shape != factors.shape
            or len(points) <= points.shape[1]
            or not np.isfinite(points).all()
        ):
            raise ValueError("Aligned control features and rank factors required")
        m = points.mean(0)
        matrix = np.linalg.lstsq(points - m, factors, rcond=1e-10)[0]
        return cls(m, matrix)

    def transform(self, points):
        return (points - self.center) @ self.matrix

    def inverse(self, factors):
        return factors @ np.linalg.inv(self.matrix) + self.center


def condition(m, z):
    """No target identifier, lookup, validation statistics or group-specific side channel."""
    c = m.chart
    if (
        c.op.ns
        or c.op.nm
        or c.profile.indices[0] != 0
        or c.cross.k != 8
        or c.cross.q != 8
    ):
        raise ValueError(
            "Expected the depth / seven-axis graph and detection histogram"
        )
    if z.shape[-1] != m.width or not np.isfinite(z).all():
        raise ValueError("Wrong population vector")
    raw = m.from_coordinates(z)
    p = probabilities(raw[..., -c.profile.width : -c.profile.width + 32])[..., 0, :]
    v = (np.sinh(grid) * c.profile.scale[0] + c.profile.offset[0]).clip(0, 1)
    detect = p @ v
    var = (p * (v - detect[..., None]) ** 2).sum(-1)
    mean = np.concatenate(
        [raw[..., c.j : c.j + 1], detect[..., None], raw[..., c.start : c.j]], -1
    )
    cov = c.cross.matrix(raw[..., : c.main])
    d = np.diagonal(cov, axis1=-2, axis2=-1)
    sd = np.sqrt(np.concatenate([d[..., -1:], var[..., None], d[..., :-1]], -1).clip(0))
    return z[..., c.start :].astype("f"), mean.astype("f"), sd.astype("f")
