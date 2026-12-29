"""A single continuous population vector with two fitted affine velocity blocks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.cross_moments.flow import centered_flow
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.pop_fm.beta.histograms import Histograms
from src.nn.sc_fm.nu_condition import predict
from src.nn.scp_fm.log_chart import LogPopulationFlow, aligned_lift
from src.nn.scp_fm.population import shrink


def contrasts(k):
    q = np.eye(k + 1)[:, :k]
    q[-1] = -1
    return np.linalg.qr(q, mode="reduced")[0]


def logratio(z, k=32, smooth=1 / 2048):
    a = z.astype(float).reshape(*z.shape[:-1], -1, k)
    p = np.concatenate([a, 1 - a.sum(-1, keepdims=True)], axis=-1)
    if p.min() < -1e-5:
        raise ValueError("Negative mass in a population histogram")
    return (np.log(p.clip(0) + smooth) @ contrasts(k)).reshape(z.shape)


def softmax(u, k=32):
    x = u.reshape(*u.shape[:-1], -1, k) @ contrasts(k).T
    p = np.exp(x - x.max(-1, keepdims=True))
    return (p / p.sum(-1, keepdims=True))[..., :-1].reshape(u.shape)


@dataclass
class ShapeFlow:
    initial: np.ndarray
    mean: np.ndarray
    operator: np.ndarray
    pooled: np.ndarray
    response: np.ndarray
    c0: np.ndarray
    c1: np.ndarray

    @classmethod
    def fit(cls, controls, targets, weights, k=32):
        a = logratio(controls, k)
        b = logratio(targets, k)
        avg = b.mean(1)
        location = weights @ avg

        def cov(x):
            y = x.reshape(-1, k)
            c = np.cov(y.T)
            return 0.90 * c + 0.1 * np.eye(k) * np.trace(c) / k

        c0, c1 = [
            np.stack([cov(x[..., i : i + k]) for i in range(0, a.shape[-1], k)])
            for x in [a, b - avg[:, None]]
        ]

        def solve(t):
            return np.stack(
                [
                    centered_flow(x + t * (y - x), y + t * (x - y), 16)
                    for x, y in zip(c0, c1, strict=True)
                ]
            )

        return cls(
            a.mean(0), location, solve(0), solve(0.25), avg - avg.mean(0), c0, c1
        )

    def transport(self, z, delta, method="flow"):
        if method == "identity":
            return z.copy()
        u = logratio(z) - self.initial
        if method in ["flow", "pooled"]:
            op = self.operator if method == "flow" else self.pooled
            u = np.einsum(
                "...nk,nkl->...nl", u.reshape(*u.shape[:-1], len(op), op.shape[-1]), op
            ).reshape(u.shape)
        elif method == "mean":
            u = u * 0
        elif method != "translation":
            raise ValueError("Unknown histogram method")
        return softmax(self.mean + delta + u)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**dict(f))


@dataclass
class Tau:
    model: LogPopulationFlow
    readout: Hurdle
    hist: Histograms
    shape: ShapeFlow

    @property
    def width(self):
        return self.model.codec.width + self.hist.width

    def prepare(self, names):
        m = self.model
        c, d = m.prepare(names)
        ix = {g: i for i, g in enumerate(m.genes)}
        indices = np.asarray([ix[t] for t in names])
        dc = 0.5 * predict(
            **dict(m.train, y=self.shape.response),
            query=indices,
            style="profile",
            kind="linear",
            ridge=3.0,
        )
        return c, d, dc

    def encode(self, counts):
        return np.concatenate(
            [self.model.codec.encode(counts), self.hist.encode(counts)]
        )

    def transport(self, z, context, method="pooled", shape_method=None, operator=None):
        if z.shape != (self.width,) or not np.isfinite(z).all():
            raise ValueError("Invalid population state")
        c, d, dc = context
        m = self.model
        op = m.flow if operator is None else operator
        if method == "pooled" and operator is None:
            op = shrink(m.flow, 0.5)
        k = m.codec.width
        y = m.transport(z[:k], c + d, "flow" if method == "pooled" else method, op)
        h = self.shape.transport(
            z[k:], dc, method if shape_method is None else shape_method
        )
        return np.concatenate([y, h])

    def decode(self, endpoint, seed=17):
        if endpoint.shape != (self.width,) or not np.isfinite(endpoint).all():
            raise ValueError("Invalid population endpoint")
        b = self.model.codec
        d = self.hist.decoder(self.readout, b.basis, endpoint[b.width :], 128, seed)
        return d.decode(aligned_lift(b, endpoint[: b.width]), 2)

    def predict(self, counts, target, seed=17, method="pooled"):
        if counts.shape != (128, len(self.model.genes)):
            raise ValueError("Expected 128 control cells in panel order")
        x = self.encode(counts)
        context = tuple(w[0] for w in self.prepare([target]))
        y = self.transport(x, context, method)
        return self.decode(y, seed), x, y

    def save(self, path):
        path = Path(path)
        self.model.save(path)
        self.readout.save(path / "hurdle.npz")
        self.hist.save(path / "hist.npz")
        self.shape.save(path / "hist_flow.npz")

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls(
            LogPopulationFlow.load(path),
            Hurdle.load(path / "hurdle.npz"),
            Histograms.load(path / "hist.npz"),
            ShapeFlow.load(path / "hist_flow.npz"),
        )
