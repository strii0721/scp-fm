"""One conditional velocity for location, depth, covariance and higher moments.

Inputs and outputs are count populations. The only per-population information
sent to the generative model is the predicted float32 endpoint. Covariance is
modeled in a subspace and an isotropic orthogonal complement. The complement
is integrated too, so rank is not the dimension of the transported state.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.coordinates import StateChart
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.pop_fm.beta.histograms import Histograms
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive
from src.nn.pop_fm.beta.sparse.covariance import Cross
from src.nn.sc_fm.nu_condition import predict
from src.nn.scp_fm.alternate import cov_est
from src.nn.scp_fm.response import retention
from src.nn.scp_fm.upsilon import ShortFlow, Upsilon, integrate


def power(c, exponent):
    eig, u = np.linalg.eigh((c + c.T) / 2)
    if np.min(eig) <= 0:
        raise ValueError("Expected positive definite covariance")
    return (u * eig**exponent) @ u.T


def matrix_path(a, b, method, steps):
    if steps < 1:
        raise ValueError("Expected at least one step")
    if method == "pooled":
        return integrate(0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b, steps)
    if method == "flow":
        return integrate(a, b, steps)
    start = np.eye(len(a))
    if method == "ot":
        u = power(a, 0.5)
        v = power(a, -0.5)
        last = v @ power(u @ b @ u, 0.5) @ v
    elif method == "translation":
        last = start
    elif method == "mean":
        last = np.zeros_like(start)
    else:
        raise ValueError("Unknown velocity")
    return np.linspace(start, last, steps + 1)


def directions(m, idx):
    return np.pad(m.model.chart.directions(idx), ((0, 0), (0, m.hist.width)))


@dataclass
class Phi:
    codec: Upsilon
    root: bool
    center: np.ndarray
    scale: np.ndarray
    mean: np.ndarray
    basis: np.ndarray
    y: np.ndarray
    c0: np.ndarray
    c1: np.ndarray
    v0: float
    v1: float

    @property
    def genes(self):
        return self.codec.genes

    @property
    def width(self):
        return self.codec.width

    @cached_property
    def chart(self):
        return StateChart.of(self.codec, self.root)

    @classmethod
    def fit(
        cls,
        codec,
        control,
        draws,
        population,
        target_means,
        weights,
        root=True,
        scaling="fixed",
        rank=64,
        chart=None,
        multiplier=None,
    ):
        if chart is None:
            chart = StateChart.of(codec, root)
        a = chart.transform(control)
        w = chart.transform(draws)
        t = chart.transform(population)
        if not 1 < rank < min(t.shape) or w.shape[0] != len(t) or w.shape[1] < 2:
            raise ValueError("Invalid model rank or resampling design")
        center = a.mean(0)
        scale, _ = chart.calibrate(a, w, scaling)
        if multiplier is not None:
            r = np.asarray(multiplier, dtype=float)
            if r.shape != scale.shape or not np.all(np.isfinite(r) & (r > 0)):
                raise ValueError(
                    "Expected one positive coordinate multiplier per field"
                )
            scale = scale * r
        # Use a shared finite-population bias estimate only on nonlinear coordinates.
        j = chart.j + 1
        if not getattr(chart, "additive", False):
            t[:, j:] += (w.mean(1) - t).mean(0)[j:]
        residual = (w - t[:, None]) * scale
        idx = codec.model.train["idx"]
        t += (codec.model.baseline[idx] - target_means)[:, None] * directions(
            codec, idx
        )
        t = (t - center) * scale
        mean = np.average(t, axis=0, weights=weights)
        direct = mean / np.linalg.norm(mean).clip(1e-12)
        delta = t - t.mean(0)
        r = delta - np.outer(delta @ direct, direct)
        u = np.linalg.eigh(r @ r.T)[1][:, -1:-rank:-1]
        q = np.linalg.qr(np.column_stack([direct, r.T @ u]), mode="reduced")[0]
        c0, v0 = cov_est((a - center) * scale, q)
        c1, v1 = cov_est(residual, q)
        return cls(codec, root, center, scale, mean, q, delta @ q, c0, c1, v0, v1)

    def encode(self, counts):
        return self.codec.encode(counts)

    def coordinates(self, x):
        return ((self.chart.transform(x) - self.center) * self.scale).astype("f")

    def from_coordinates(self, z):
        return self.chart.restore(z / self.scale + self.center).astype("f")

    def prepare(self, names):
        m = self.codec.model
        lut = {g: i for i, g in enumerate(m.genes)}
        if not len(names) or any(t not in lut for t in names):
            raise ValueError("Supply targets present in the fitted panel")
        idx = np.asarray([lut[t] for t in names])
        h = predict(
            **dict(m.train, y=self.y),
            query=idx,
            style="profile",
            kind="linear",
            ridge=3.0,
        )
        x = m.baseline[idx]
        direct = retention(x, "slope", m.beta) - x
        return (0.5 * h) @ self.basis.T, directions(self.codec, idx) * (
            direct[:, None] * self.scale
        )

    def operators(self, method, steps):
        main = matrix_path(self.c0, self.c1, method, steps)
        tail = matrix_path(np.array([[self.v0]]), np.array([[self.v1]]), method, steps)
        return main, tail[:, 0, :]

    @cached_property
    def cache(self):
        return {}

    def path(self, z, context, method="pooled", steps=16):
        self.codec._check(z)
        c, d = context
        drift = self.mean + c + d
        self.codec._check(drift)
        if (method, steps) not in self.cache:
            self.cache[method, steps] = self.operators(method, steps)
        main, tail = self.cache[method, steps]
        q = self.basis
        v = z @ q
        t = np.linspace(0, 1, steps + 1)[:, None]
        return (v @ main) @ q.T + tail * (z - v @ q.T) + t * drift

    def transport(self, z, context, method="pooled"):
        self.codec._check(z)
        c, d = context
        self.codec._check(self.mean + c + d)
        if (method, 16) not in self.cache:
            self.cache[method, 16] = self.operators(method, 16)
        op, tail = self.cache[method, 16]
        v = z @ self.basis
        w = (v @ op[-1]) @ self.basis.T + tail[-1] * (z - v @ self.basis.T)
        return (w + (self.mean + c + d)).astype("f")

    def lift(self, z):
        return self.codec.lift(self.from_coordinates(z))

    def decode(self, z, seed=17, sweeps=4, strata="fixed", n=128):
        return self.codec.decode(self.from_coordinates(z), seed, sweeps, strata, n)

    def predict(self, counts, target, seed=17, method="pooled"):
        if counts.shape != (128, len(self.genes)):
            raise ValueError("Use 128 control cells in model gene order")
        z = self.coordinates(self.encode(counts))
        ctx = tuple(a[0] for a in self.prepare([target]))
        y = self.transport(z, ctx, method)
        return self.decode(y, seed), z, y

    def save(self, path):
        p = Path(path)
        p.mkdir(exist_ok=True, parents=True)
        # Store only the feature maps and the readout of the earlier model.
        b = self.codec.model
        b.codec.ref.save(p / "codec.npz")
        b.codec.save(p / "block.npz")
        b.cross.save(p / "cross.npz")
        self.codec.readout.save(p / "hurdle.npz")
        self.codec.hist.save(p / "hist.npz")
        np.savez(
            p / "descriptor.npz",
            genes=b.genes,
            baseline=b.baseline,
            beta=b.beta,
            **{k: b.train[k] for k in ("profiles", "idx")},
        )
        np.savez(
            p / "velocity.npz",
            **{k: getattr(self, k) for k in self.__dataclass_fields__ if k != "codec"},
        )

    @classmethod
    def load(cls, path, codec_cls=Adaptive, cross_cls=Cross, histogram_cls=Histograms):
        p = Path(path)
        with np.load(p / "descriptor.npz", allow_pickle=False) as f:
            d = dict(f)
        b = codec_cls.load(p / "block.npz", PopulationCodec.load(p / "codec.npz"))
        m = ShortFlow(
            b,
            None,
            d.pop("genes"),
            d.pop("baseline"),
            dict(control=None, idx=d["idx"], profiles=d["profiles"]),
            cross_cls.load(p / "cross.npz"),
            d["beta"],
        )
        codec = Upsilon(
            m, Hurdle.load(p / "hurdle.npz"), histogram_cls.load(p / "hist.npz"), None
        )
        with np.load(p / "velocity.npz", allow_pickle=False) as f:
            state = dict(f)
        for k in ("v0", "v1", "root"):
            state[k] = state[k].item()
        obj = cls(codec, **state)
        if (
            obj.center.shape != (obj.width,)
            or obj.scale.shape != obj.center.shape
            or not (obj.scale > 0).all()
        ):
            raise ValueError("Inconsistent feature calibration")
        return obj
