"""Population velocity over compact linear shape measurements and a PSD chart."""

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.local.mixed import DepthLocal, attenuate
from src.nn.pop_fm.beta.local.readout import standard
from src.nn.pop_fm.beta.compact import Graph, LocalProjection
from src.nn.pop_fm.beta.coordinates import mass, sphere
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.pop_fm.beta.completion import covariance
from src.nn.scp_fm.chi import LocalCoordinates, LocalFlow, feasible
from src.nn.scp_fm.phi import Phi


@dataclass
class GraphCoordinates(LocalCoordinates):
    projection: LocalProjection = None

    @classmethod
    def build(cls, u, stats):
        m = u.model
        b = m.codec
        if (
            m.cross.k < 8
            or not isinstance(u.hist, LocalProjection)
            or not np.allclose(
                m.cross.rotation[:, :8],
                np.roll(np.eye(m.cross.p), -1, axis=0)[:, :8],
                atol=1e-8,
            )
        ):
            raise ValueError(
                "Expected depth and PC1 to PC7 first, plus projected local statistics"
            )
        return cls(m.cross, b.n_mean, b.depth_index, u.width, True, stats, True, u.hist)

    def transform(self, x):
        if x.shape[-1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid additive representation")
        j = self.main
        v = self.cross.convert(x[..., :j])
        h = sphere(x[..., j : j + 32])
        r = (
            x[..., j + 32 :].astype(float)
            - self.reference(x[..., :j]) @ self.projection.axes
        )
        return np.concatenate([v, h, r], axis=-1)

    def restore(self, y, expand=False):
        if y.shape[-1] != self.width or not np.isfinite(y).all():
            raise ValueError("Invalid velocity coordinates")
        j = self.main
        v = self.cross.convert(y[..., :j].astype(float), True)
        h = mass(y[..., j : j + 32])
        b = self.reference(v)
        r = y[..., j + 32 :].astype(float)
        a = self.projection.axes
        u = b + r @ a.T if expand else b @ a + r
        return np.concatenate([v, h, u], axis=-1)


def training_moments(parent, train):
    """Use the training-only shared projection before thinning the shape block."""
    b = parent.field.codec.model.codec
    z = b.take(train["full"]).astype(float)
    j = b.depth_index
    full = covariance(z, z[..., b.n_mean : j], j, b.basis.log_depth)
    raw = parent.chart.cross.take(z)
    residual = train["high"][..., 32:].astype(float) - parent.chart.reference(raw)
    return full[:, 1:], residual.reshape(-1, 224)


class OmegaFlow(LocalFlow):
    """Transport all compact coordinates, lift to a count decoder only at the end."""

    @cached_property
    def chart(self):
        return GraphCoordinates.build(self.field.codec, self.stats)

    @classmethod
    def fit_from(cls, parent, train, q, r, means=None, cache=None, scaling="fixed"):
        old = parent.field.codec.model
        b = old.codec if means is None else means
        if not isinstance(b, Allocated) or not parent.residual:
            raise ValueError(
                "Use an allocated orthogonal mean and residual shape model"
            )
        cov, residual = training_moments(parent, train) if cache is None else cache
        graph = Graph.learn(cov, b.basis.log_depth, q)
        projection = LocalProjection.fit(residual, r)
        codec = replace(
            parent.field.codec,
            model=replace(old, codec=b, cross=graph),
            hist=projection,
        )
        chart = GraphCoordinates.build(codec, parent.stats)

        def raw(x, y):
            return np.concatenate(
                [graph.take(b.take(x)), projection.take(y)], axis=-1
            ).astype("f")

        t = raw(train["full"], train["high"])
        c = raw(train["controls"], train["hc"])
        idx = old.train["idx"]
        direct = train["full"][np.arange(len(idx)), 0, idx]
        field = Phi.fit(
            codec,
            c,
            t[:, 1:],
            t[:, 0],
            direct,
            train["weights"],
            rank=parent.field.basis.shape[1],
            chart=chart,
            scaling=scaling,
        )
        return cls(
            field, parent.stats, parent.local_strength, parent.depth_strength, True
        )

    def encode(self, counts):
        c = self.field.codec.model
        main = c.cross.take(c.codec.encode(counts))
        h = self.stats.vector(self.stats.project(counts, c.codec.basis), "mixed")
        return np.r_[main, self.field.codec.hist.take(h)].astype("f")

    def expand(self, y):
        return self.chart.restore(
            y / self.field.scale + self.field.center, expand=True
        ).astype("f")

    def lift(self, y, fix=True):
        full, h = self.codec.lift(self.expand(y))
        mu, cov = standard(self.stats, self.codec.basis, full)
        base = self.stats.reference_at(mu, cov, "mixed")
        h = attenuate(h, base, self.local_strength, self.depth_strength)
        return full, feasible(h, mu, cov) if fix else h

    @classmethod
    def load(cls, path):
        p = Path(path)
        with np.load(p / "mixture.npz", allow_pickle=False) as f:
            u, v, r = [f[k].item() for k in ["local", "depth", "residual"]]
        if not r:
            raise ValueError("Expected local residual correction")
        field = Phi.load(p, Allocated, Graph, LocalProjection)
        return cls(field, DepthLocal.load(p / "local.npz"), u, v, True)
