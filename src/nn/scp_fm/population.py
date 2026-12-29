"""Control counts -> additive state -> conditional flow -> counts.

All intervention information enters the velocity, never the integer readout.
This module has no dependencies on a benchmark, labels or a dataset loader.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.cross_moments.flow import centered_flow
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.sc_fm.nu_condition import predict
from src.nn.sc_fm.nu_covariance import Within, robust_weights
from src.nn.sc_fm.nu_flow import AffineFlow


class Chart(Within):
    def __init__(self, codec):
        self.codec = codec
        self.indices = (
            range(codec.n_mean) if isinstance(codec, BlockCodec) else codec.indices
        )
        self.depth_index = codec.depth_index
        self.avg = codec.avg
        self.ld = codec.basis.log_depth

    def directions(self, index):
        """In within-population coordinates a shift of one mean is an exact translation."""
        b = self.codec
        index = np.atleast_1d(index)
        out = np.zeros((len(index), b.width))
        boundary = len(self.indices)
        q = b.basis.axes[index].astype(float)
        out[:, boundary : self.depth_index] = q
        if isinstance(b, BlockCodec):
            if not b.orthogonal:
                raise ValueError("Expected projected residuals in an orthogonal chart")
            delta = -q @ b.basis.axes.T
            delta[np.arange(len(index)), index] += 1
            out[:, :boundary] = b.project(delta)
        else:
            out[:, :boundary] = b.indices[None, :] == index[:, None]
        return out


def shrink(flow, factor):
    if not 0 <= factor <= 1:
        raise ValueError("Invalid covariance pooling")

    def pool(x, y):
        return x * (1 - factor / 2) + y * (factor / 2)

    c0, c1 = pool(flow.c0, flow.c1), pool(flow.c1, flow.c0)
    v0, v1 = pool(flow.v0, flow.v1), pool(flow.v1, flow.v0)
    return replace(
        flow,
        c0=c0,
        c1=c1,
        v0=v0,
        v1=v1,
        coupling=centered_flow(c0, c1),
        tail=float(centered_flow(np.array([[v0]]), np.array([[v1]]))[0, 0]),
    )


def fit_operator(codec, full, base, controls, idx, rank=64, chart_type=Chart):
    chart = chart_type(codec)
    k, j = len(chart.indices), chart.depth_index
    z = chart.take(full).astype(float)
    w = chart.take(base).astype(float)
    if hasattr(chart, "debias"):
        z, w = chart.debias(z, w, chart.take(controls))
    a = base[idx].astype(float)
    b = full[np.arange(len(idx)), 0, idx].astype(float)
    direct = float(np.clip((a @ b) / (a @ a + 1e-10), 0, 1))
    z += (a - b)[:, None, None] * chart.directions(idx)[:, None, :]
    f = AffineFlow(w, None, None, j, np.ones(len(w)), None, 0, None, None, 0, 0, direct)
    t = f.coordinates(z[:, 0])
    for part in np.split(np.arange(len(w)), [k, j, j + 2]):
        f.scale[part] = 1 / np.sqrt(max(np.sum(np.var(t[:, part], axis=0)), 1e-10))
    t = f.coordinates(z[:, 0])
    weights = robust_weights(z[:, 0, k:j])
    f.mean = weights @ t
    direction = f.mean / np.linalg.norm(f.mean).clip(1e-8)
    r = t - t.mean(0)
    r -= np.outer(r @ direction, direction)
    u = np.linalg.eigh(r @ r.T)[1][:, -1:-rank:-1]
    f.basis = np.linalg.qr(np.column_stack((direction, r.T @ u)), mode="reduced")[0]

    def covariance(x):
        x = x.reshape(-1, len(w))
        x = x - x.mean(0)
        h = x @ f.basis
        c = np.cov(h.T)
        v = (np.sum(x * x) - np.sum(h * h)) / (len(x) - 1)
        return c + np.eye(rank) * 1e-4 * np.trace(c) / rank, float(v)

    f.c0, f.v0 = covariance(f.coordinates(chart.take(controls)))
    f.c1, f.v1 = covariance(f.coordinates(z[:, 1:]) - t[:, None])
    return shrink(f, 0), (t - t.mean(0)) @ f.basis, weights


@dataclass
class PopulationFlow:
    codec: PopulationCodec | BlockCodec
    flow: AffineFlow
    genes: np.ndarray
    baseline: np.ndarray
    train: dict

    @property
    def chart(self):
        return Chart(self.codec)

    def prepare(self, targets, style="profile", factor=0.5, ridge=3.0, kind="linear"):
        lookup = {g: i for i, g in enumerate(self.genes)}
        if not targets or any(t not in lookup for t in targets):
            raise ValueError("Supply targets present in the training panel")
        idx = np.asarray([lookup[t] for t in targets])
        delta = factor * predict(
            **self.train, query=idx, style=style, kind=kind, ridge=ridge
        )
        effect = (self.flow.direct - 1) * self.baseline[idx]
        direct = self.chart.directions(idx) * (effect[:, None] * self.flow.scale)
        return delta @ self.flow.basis.T, direct

    def transport(self, x, shift, method="flow", flow=None):
        f = flow or self.flow
        u = self.chart.convert(x)
        result = f.predict(u, method=method)
        return self.chart.convert(result + (f.raw(shift) - f.center), True)

    def generate(self, source, target, bank, seed=17, method="flow"):
        if (
            source.shape != (128, len(self.genes))
            or bank.ndim != 2
            or bank.shape[1] != len(self.genes)
            or len(bank) < 128
        ):
            raise ValueError(
                "The trained flow expects 128 cells and an independent aligned bank of at least 128 cells"
            )
        index = np.random.default_rng(seed).choice(len(bank), 128, replace=False)
        init = bank[index]
        cond, direct = self.prepare([target])
        x = self.codec.encode(source)
        y = self.transport(x, cond[0] + direct[0], method)
        return self.codec.decode(y, init, seed), x, y

    def save(self, path):
        path = Path(path)
        path.mkdir(exist_ok=True, parents=True)
        block = isinstance(self.codec, BlockCodec)
        if block:
            self.codec.save(path / "block.npz")
        (self.codec.ref if block else self.codec).save(path / "codec.npz")
        self.flow.save(path / "operator.npz")
        np.savez(
            path / "descriptor.npz",
            genes=self.genes,
            baseline=self.baseline,
            block=block,
            **self.train,
        )

    @classmethod
    def load(cls, path):
        path = Path(path)
        with np.load(path / "descriptor.npz", allow_pickle=False) as data:
            d = dict(data)
        c = PopulationCodec.load(path / "codec.npz")
        if d.pop("block"):
            c = BlockCodec.load(path / "block.npz", c)
        return cls(
            c,
            AffineFlow.load(path / "operator.npz"),
            d.pop("genes"),
            d.pop("baseline"),
            d,
        )
