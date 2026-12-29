"""Continuous flow matching between compact population codes.

Only the velocity sees the intervention. At readout time, the saved endpoint
and independent randomness suffice to generate a nonnegative count population.
"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.pop_fm.beta.histograms import Histograms
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive
from src.nn.pop_fm.beta.sparse.covariance import Cross
from src.nn.sc_fm.nu_condition import predict
from src.nn.sc_fm.nu_flow import AffineFlow
from src.nn.scp_fm.log_chart import LogChart, aligned_lift
from src.nn.scp_fm.population import PopulationFlow, fit_operator, shrink
from src.nn.scp_fm.response import retention
from src.nn.scp_fm.tau import ShapeFlow, Tau, logratio, softmax


class ShortChart(LogChart):
    def __init__(self, codec, cross):
        super().__init__(codec)
        self.cross = cross

    @property
    def width(self):
        return self.depth_index + 1 + self.cross.size

    def take(self, full):
        return self.convert(self.cross.take(self.codec.take(full)))

    def directions(self, index):
        # In the centered chart, a location change leaves all shape fields alone.
        return super().directions(index)[..., : self.width]

    def convert(self, z, inverse=False):
        if z.shape[-1] != self.width:
            raise ValueError("Unexpected width for compressed coordinates")
        return self.cross.convert(z, inverse)


@dataclass
class ShortFlow(PopulationFlow):
    cross: Cross
    beta: np.ndarray

    @property
    def chart(self):
        return ShortChart(self.codec, self.cross)

    def prepare(self, targets, style="profile", factor=0.5, ridge=3.0, kind="linear"):
        lookup = {g: i for i, g in enumerate(self.genes)}
        if len(targets) == 0 or any(t not in lookup for t in targets):
            raise ValueError("Target must be a gene in the fitted panel")
        idx = np.asarray([lookup[t] for t in targets])
        delta = factor * predict(
            **self.train, query=idx, style=style, kind=kind, ridge=ridge
        )
        x = self.baseline[idx]
        effect = retention(x, "slope", self.beta) - x
        direct = self.chart.directions(idx) * (effect[:, None] * self.flow.scale)
        return delta @ self.flow.basis.T, direct

    def save(self, path):
        super().save(path)
        self.cross.save(Path(path) / "cross.npz")
        np.save(Path(path) / "retention.npy", self.beta, allow_pickle=False)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with np.load(path / "descriptor.npz", allow_pickle=False) as f:
            d = dict(f)
        if not d.pop("block"):
            raise ValueError("Expected a compressed population model")
        b = Adaptive.load(path / "block.npz", PopulationCodec.load(path / "codec.npz"))
        return cls(
            b,
            AffineFlow.load(path / "operator.npz"),
            d.pop("genes"),
            d.pop("baseline"),
            d,
            Cross.load(path / "cross.npz"),
            np.load(path / "retention.npy", allow_pickle=False),
        )

    def generate(self, *args, **kwargs):
        raise TypeError(
            "Use Upsilon.predict for the histogram-conditioned count readout"
        )


def integrate(c0, c1, steps=16):
    """Midpoint solution operator at every grid point, including the source."""
    if steps < 1:
        raise ValueError("A positive number of integration steps is required")

    def field(t):
        return np.linalg.solve((1 - t) ** 2 * c0 + t * t * c1, t * c1 - (1 - t) * c0)

    z = np.eye(len(c0))
    path = [z]
    for i in range(steps):
        mid = z + (z @ field(i / steps)) / (2 * steps)
        z = z + (mid @ field((i + 0.5) / steps)) / steps
        path.append(z)
    return np.stack(path)


def hist_inverse(u, smooth=1 / 2048):
    # Undo training smoothing. New endpoints outside the original range project
    # onto nonnegative mass and are normalized per axis.
    p = softmax(u).reshape(*u.shape[:-1], -1, 32)
    q = np.concatenate((p, 1 - p.sum(-1, keepdims=True)), axis=-1)
    q = (q * (1 + 33 * smooth) - smooth).clip(0)
    q /= q.sum(-1, keepdims=True)
    return q[..., :-1].reshape(u.shape)


@dataclass
class Upsilon(Tau):
    model: ShortFlow

    @property
    def width(self):
        return self.model.chart.width + self.hist.width

    @property
    def genes(self):
        return self.model.genes

    @classmethod
    def fit(cls, reference, codec, cross, train, base, controls, idx, beta):
        f, y, _ = fit_operator(
            codec,
            train,
            base,
            controls,
            idx,
            chart_type=partial(ShortChart, cross=cross),
        )
        p = reference.model
        m = ShortFlow(
            codec, f, p.genes, p.baseline, dict(p.train, y=y), cross, np.asarray(beta)
        )
        return cls(m, reference.readout, reference.hist, reference.shape)

    def encode(self, counts):
        b = self.model.codec
        x = self.model.cross.take(b.encode(counts))
        return np.concatenate((x, self.hist.encode(counts))).astype("f")

    def _check(self, x):
        if x.shape != (self.width,) or not np.isfinite(x).all():
            raise ValueError("Expected a finite population code with the fitted width")

    def coordinates(self, x):
        self._check(x)
        j = self.model.chart.width
        p = self.model.flow.coordinates(self.model.chart.convert(x[:j]))
        return np.r_[p, logratio(x[j:]) - self.shape.initial]

    def from_coordinates(self, v):
        self._check(v)
        j = self.model.chart.width
        x = self.model.chart.convert(self.model.flow.raw(v[:j]), True)
        h = hist_inverse(v[j:] + self.shape.initial)
        return np.r_[x, h].astype("f")

    def transport(self, z, context, method="pooled", operator=None):
        self._check(z)
        c, d, h = context
        j = self.model.chart.width
        if operator is None:
            operator = (
                shrink(self.model.flow, 0.5) if method == "pooled" else self.model.flow
            )
        y = self.model.transport(
            z[:j], c + d, "flow" if method == "pooled" else method, operator
        )
        u = logratio(z[j:]) - self.shape.initial
        if method in ("flow", "pooled"):
            op = self.shape.pooled if method == "pooled" else self.shape.operator
            u = np.einsum("nk,nkl->nl", u.reshape(len(op), -1), op).reshape(-1)
        elif method == "mean":
            u *= 0
        elif method != "translation":
            raise ValueError("Unknown method")
        y = np.r_[y, hist_inverse(u + self.shape.mean + h)].astype("f")
        self._check(y)
        return y

    def path(self, z, context, steps=16, method="pooled"):
        """Solve the velocity on a grid, returning all states in transport coordinates."""
        if method not in ("pooled", "flow", "translation") or steps < 1:
            raise ValueError("Invalid path parameters")
        j = self.model.chart.width
        c, d, h = context
        x = self.coordinates(z)
        f = shrink(self.model.flow, 0.5) if method == "pooled" else self.model.flow
        t = np.linspace(0, 1, steps + 1)[:, None]
        drift = np.r_[f.mean + c + d, self.shape.mean + h - self.shape.initial]
        if method == "translation":
            return x + t * drift
        y = x[:j] @ f.basis
        a = (y @ integrate(f.c0, f.c1, steps)) @ f.basis.T
        tail = integrate(np.array([[f.v0]]), np.array([[f.v1]]), steps)[:, 0, :]
        a += tail * (x[:j] - y @ f.basis.T)
        w = 0.25 if method == "pooled" else 0.0
        b = []
        for v, g, l in zip(
            x[j:].reshape(-1, 32), self.shape.c0, self.shape.c1, strict=True
        ):
            b.append(v @ integrate((1 - w) * g + w * l, (1 - w) * l + w * g, steps))
        return np.column_stack([a, *b]) + t * drift

    def lift(self, z):
        self._check(z)
        j = self.model.chart.width
        b = self.model.codec
        return aligned_lift(b, self.model.cross.expand(z[:j])), z[j:]

    def decode(self, endpoint, seed=17, sweeps=4, strata="fixed", n=128):
        if n < 2 or sweeps < 0:
            raise ValueError("Invalid requested population size or iteration count")
        b = self.model.codec
        full, h = self.lift(endpoint)
        d = self.hist.decoder(self.readout, b.basis, h, n, seed)
        return d.shape(d.marginal(full), full, sweeps, strata=strata)

    def predict(
        self, counts, target, seed=17, method="pooled", sweeps=4, strata="fixed"
    ):
        if counts.shape != (128, len(self.genes)):
            raise ValueError("Use 128 control cells in model gene order")
        x = self.encode(counts)
        c = tuple(v[0] for v in self.prepare([target]))
        y = self.transport(x, c, method)
        return self.decode(y, seed, sweeps, strata), x, y

    @classmethod
    def load(cls, path):
        path = Path(path)
        model = cls(
            ShortFlow.load(path),
            Hurdle.load(path / "hurdle.npz"),
            Histograms.load(path / "hist.npz"),
            ShapeFlow.load(path / "hist_flow.npz"),
        )
        if model.width != len(model.model.flow.center) + model.hist.width:
            raise ValueError("Inconsistent model dimensions")
        return model
