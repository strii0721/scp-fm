"""Conditional transport of one additive multiscale population representation."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.local.mixed import DepthLocal, attenuate
from src.nn.pop_fm.beta.local.readout import Chi, standard
from src.nn.pop_fm.beta.coordinates import StateChart, mass, root_fields, sphere
from src.nn.scp_fm.phi import Phi


@dataclass
class LocalCoordinates(StateChart):
    stats: DepthLocal = None
    residual: bool = True

    @classmethod
    def make(cls, u, s, residual=True):
        x = StateChart.of(u)
        if (
            x.cross.k < 8
            or x.width - x.main != 256
            or not np.allclose(x.cross.rotation[:7, 1:8], np.eye(7))
        ):
            raise ValueError("Required depth and seven principal axes are missing")
        return cls(**vars(x), stats=s, residual=residual)

    def reference(self, z):
        p = self.stats
        v, m = self.cross.block(z)
        cov = self.cross.unpack(v - m)[0][..., :8, :8] / np.outer(p.scale, p.scale)
        i = np.r_[self.j, np.arange(self.start, self.start + 7)]
        u = (z[..., i] - p.offset) / p.scale
        h = np.stack(
            [
                p.reference_at(a, c, "mixed")[32:]
                for a, c in zip(u.reshape(-1, 8), cov.reshape(-1, 8, 8), strict=True)
            ]
        )
        return h.reshape(*z.shape[:-1], 224)

    def transform(self, x):
        if x.shape[-1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid population code")
        p = x[..., : self.main]
        h = x[..., self.main : self.main + 32]
        v = x[..., -224:].astype(float)
        if self.residual:
            v -= self.reference(p)
        return np.concatenate([root_fields(self.cross, p), sphere(h), v], axis=-1)

    def restore(self, u):
        if u.shape[-1] != self.width or not np.isfinite(u).all():
            raise ValueError("Invalid local state")
        z = root_fields(self.cross, u[..., : self.main], True)
        h = mass(u[..., self.main : self.main + 32])
        tail = u[..., -224:].astype(float)
        if self.residual:
            tail += self.reference(z)
        return np.concatenate([z, h, tail], axis=-1)


def feasible(v, mu, cov):
    """Enforce necessary moment inequalities before fitting a count population.

    This is not sufficient for exact attainability by soft assignments.
    The subsequent constrained point-cloud fit produces an actual measure.
    """
    from src.nn.pop_fm.beta.local import factor

    y = v.astype(float, copy=True)
    r = y[32:].reshape(16, 14)
    p = r[:, 0].clip(0)
    p[p < 1e-9] = 0
    if p.sum() < 1.0e-12:
        p[:] = 1.0
    p /= p.sum()
    r[:, 0] = p
    r[p == 0, 1:] = 0
    # The between-center covariance cannot exceed the global covariance.
    w = r[:, 1:9] - np.outer(p, r[:, 1:9].sum(0))
    a = (w / np.sqrt(p[:, None].clip(1e-12))) @ factor(cov, True)
    l, s, t = np.linalg.svd(a, full_matrices=False)
    b = ((l * np.minimum(1, s)) @ t) @ factor(cov)
    r[:, 1:9] = np.outer(p, mu) + np.sqrt(p[:, None]) * b
    # Match each available global second moment by distributing residual variance.
    lower = r[:, 2:7] ** 2 / p[:, None].clip(1e-12)
    total = (np.diag(cov) + mu * mu)[1:6]
    budget = (total - lower.sum(0)).clip(0)
    excess = (2 * r[:, 9:14] + p[:, None] - lower).clip(0)
    excess[:, excess.sum(0) < 1.0e-12] = p[:, None]
    r[:, 9:14] = 0.5 * (lower + excess * (budget / excess.sum(0)) - p[:, None])
    return y


@dataclass
class LocalFlow:
    field: Phi
    stats: DepthLocal
    local_strength: float
    depth_strength: float
    residual: bool

    @property
    def genes(self):
        return self.field.genes

    @property
    def width(self):
        return self.field.width

    @cached_property
    def chart(self):
        return LocalCoordinates.make(self.field.codec, self.stats, self.residual)

    @cached_property
    def codec(self):
        return Chi(self.field.codec, self.stats, "mixed")

    @classmethod
    def fit(cls, codec, stats, data, strengths, residual=True, rank=64):
        chart = LocalCoordinates.make(codec, stats, residual)
        m = Phi.fit(codec, *data, chart=chart, rank=rank)
        return cls(m, stats, *strengths, residual)

    def prepare(self, names):
        return self.field.prepare(names)

    def encode(self, x):
        return self.codec.encode(x)

    def coordinates(self, x):
        return (
            (self.chart.transform(x) - self.field.center) * self.field.scale
        ).astype("f")

    def from_coordinates(self, v):
        return self.chart.restore(v / self.field.scale + self.field.center).astype("f")

    def transport(self, z, context, method="pooled"):
        return self.field.transport(z, context, method)

    def path(self, z, context, method="pooled", steps=16):
        return self.field.path(z, context, method, steps)

    def lift(self, y, fix=True):
        full, h = self.codec.lift(self.from_coordinates(y))
        mu, cov = standard(self.stats, self.codec.basis, full)
        base = self.stats.reference_at(mu, cov, "mixed")
        h = attenuate(h, base, self.local_strength, self.depth_strength)
        return full, feasible(h, mu, cov) if fix else h

    def decode(self, y, seed=17, n=128, sweeps=4, fix=True):
        full, h = self.lift(y, fix)
        return self.codec.reader(h, seed, n).decode(full, sweeps)

    def predict(self, counts, target, seed=17, method="pooled"):
        if counts.shape != (128, len(self.genes)):
            raise ValueError("Use 128 cells in model gene order")
        ctx = tuple(x[0] for x in self.prepare([target]))
        z = self.coordinates(self.encode(counts))
        y = self.transport(z, ctx, method)
        return self.decode(y, seed), z, y

    def save(self, path):
        p = Path(path)
        self.field.save(p)
        self.stats.save(p / "local.npz")
        np.savez(
            p / "mixture.npz",
            local=self.local_strength,
            depth=self.depth_strength,
            residual=self.residual,
        )

    @classmethod
    def load(cls, path):
        p = Path(path)
        with np.load(p / "mixture.npz", allow_pickle=False) as f:
            u, v, r = [f[k].item() for k in ["local", "depth", "residual"]]
        return cls(Phi.load(p), DepthLocal.load(p / "local.npz"), u, v, r)
