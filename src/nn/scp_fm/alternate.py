"""Fit a separate conditional velocity entirely in each alternative population representation."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.cross_moments.flow import centered_flow
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.histograms import features
from src.nn.pop_fm.beta.histograms.comparators import assemble, block_scale, rff, rff_parameters
from src.nn.sc_fm.nu_condition import predict
from src.nn.scp_fm.population import Chart
from src.nn.scp_fm.response import retention


def harmonic(counts, h):
    x = (features(counts, h.axes) - h.center) @ h.operator
    return rff(x, rff_parameters()).mean(0, dtype=float)


def encode(counts, h, codec, models):
    mean = expression(pad(counts)).mean(0, dtype=float)
    # The first 5404 coordinates depend on the mean alone, including for RFF.
    if not codec.orthogonal:
        raise ValueError("Mean-only comparison requires orthogonal residuals")
    pc = codec.combine(mean, np.zeros(codec.width - codec.depth_index))
    s = harmonic(counts, h) if "nonlinear" in models else None
    return {
        k: assemble(codec, mean, pc, s, k, model.extra).astype("f")
        for k, model in models.items()
    }


def directions(b, idx, model):
    if model.kind == "full":
        a = np.zeros((len(idx), len(b.avg)))
        a[np.arange(len(idx)), idx] = 1
        return a
    v = Chart(b).directions(idx)[:, : b.depth_index]
    tail = idx[:, None] == model.extra[None, :]
    return np.column_stack([v, tail if model.kind == "linear" else tail * 0])


def pooled(c0, c1):
    return centered_flow(0.75 * c0 + 0.25 * c1, 0.25 * c0 + 0.75 * c1, 16)


def cov_est(x, basis):
    x = x.reshape(-1, len(basis))
    x = x - x.mean(0)
    u = x @ basis
    a = np.cov(u.T)
    remainder = (np.sum(x * x) - np.sum(u * u)) / (len(x) - 1)
    return a + np.eye(len(a)) * (1e-4 * np.trace(a) / len(a)), float(
        max(1e-12, remainder)
    )


@dataclass
class Alternative:
    center: np.ndarray
    scale: np.ndarray
    shift: np.ndarray
    basis: np.ndarray
    op: np.ndarray
    tail: float
    coefficients: np.ndarray
    beta: np.ndarray

    def transport(self, z, condition, method="pooled"):
        if z.shape != self.center.shape or condition.shape != self.center.shape:
            raise ValueError("Mismatched population coordinates")
        x = (z.astype(float) - self.center) * self.scale
        if method == "pooled":
            u = x @ self.basis
            r = self.tail * (x - u @ self.basis.T) + (u @ self.op) @ self.basis.T
        elif method == "translation":
            r = x
        else:
            raise ValueError(method)
        return (self.center + (self.shift + condition + r) / self.scale).astype("f")

    def prepare(self, p, query, model):
        c = (
            0.5
            * predict(
                **dict(p.train, y=self.coefficients),
                query=query,
                style="profile",
                kind="linear",
                ridge=3.0,
            )
            @ self.basis.T
        )
        x = p.baseline[query]
        d = (
            (retention(x, "slope", self.beta) - x)[:, None]
            * directions(p.codec, query, model)
            * self.scale
        )
        return c, d

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
        d["tail"] = float(d["tail"])
        return cls(**d)

    @classmethod
    def fit(cls, model, b, base, controls, idx, observed, weights, beta, rank=64):
        z = (model.x.astype(float) / model.scale + model.center).reshape(
            len(idx), -1, len(model.center)
        )
        z += (base[idx] - observed)[:, None, None] * directions(b, idx, model)[
            :, None, :
        ]
        center = controls.mean(0, dtype=float)
        cols = np.arange(z.shape[-1])
        slices = (
            [cols]
            if model.kind == "full"
            else np.split(cols, [b.n_mean, b.depth_index])
        )
        scale = block_scale(z[:, 0], slices)
        x = (z - center) * scale
        t = x[:, 0]
        shift = weights @ t
        direction = shift / np.linalg.norm(shift).clip(1e-10)
        r = t - t.mean(0)
        r -= np.outer(r @ direction, direction)
        u = np.linalg.eigh(r @ r.T)[1][:, -1:-rank:-1]
        basis = np.linalg.qr(np.column_stack((direction, r.T @ u)), mode="reduced")[0]
        c0, v0 = cov_est((controls - center) * scale, basis)
        c1, v1 = cov_est(x[:, 1:] - t[:, None], basis)
        op = pooled(c0, c1)
        tail = float(pooled(np.array([[v0]]), np.array([[v1]]))[0, 0])
        goal = 0.25 * c0 + 0.75 * c1
        error = np.linalg.norm(
            op.T @ (0.75 * c0 + 0.25 * c1) @ op - goal
        ) / np.linalg.norm(goal)
        return cls(
            center,
            scale,
            shift,
            basis,
            op,
            tail,
            (t - t.mean(0)) @ basis,
            np.array(beta),
        ), float(error)
