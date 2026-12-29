"""Symmetric uncertainty about unmeasured population means.

The compressed mean operator is linear in standardized residuals. Keep
the axes, shared response and block measurements fixed, and impose bounds
symmetric around the point estimate. Projection errors must still be
reported at the iteration limit.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.allocation.innovations import Innovations


def bounded(change, bound, project, steps=20):
    if (
        change.ndim != 2
        or bound.shape != (change.shape[1],)
        or steps < 1
        or bound.min() < 0
        or not np.all(np.isfinite(change))
        or not np.isfinite(bound).all()
    ):
        raise ValueError(
            "Expected rows, symmetric nonnegative bounds and a positive number of steps"
        )
    # Von Neumann's alternating projection is not a claim of nearest point.
    v = change.astype(float)
    for _ in range(steps):
        y = project(v)
        v = np.clip(y, -bound, bound)
        if np.max(abs(y - v)) < 1.0e-8:
            break
    return v


@dataclass
class Completion:
    codec: object
    prior: Innovations

    @cached_property
    def directions(self):
        return self.codec.directions

    @cached_property
    def adjustment(self):
        return self.codec.correction / self.codec.noise

    def project(self, x):
        b = self.codec
        q = b.unobserved(x)
        return q - ((q * b.noise) @ self.directions) @ self.adjustment

    def symmetric(self, mu, change, steps=20):
        if mu.ndim != 1 or mu.shape != self.codec.noise.shape:
            raise ValueError("Incorrect mean width")
        sd = self.codec.noise
        bound = np.minimum(mu, 9.211 - mu).clip(0) / sd
        values = bounded(change / sd, bound, self.project, steps) * sd
        return values

    def observed(self, v):
        b = self.codec
        q = v @ b.basis.axes
        z = b.project(v - q @ b.basis.axes.T)
        return np.concatenate([z, q], axis=-1)

    def innovations(self, mu, style, seeds, counts=None):
        if not len(seeds):
            raise ValueError("Need at least one draw")
        if style == "normal":
            scale = np.sqrt(((mu + 1.0e-5) / (self.prior.baseline + 1.0e-5)).clip(0, 3))
            e = np.stack(
                [
                    np.random.default_rng([20801, int(seed)]).standard_normal(len(mu))
                    for seed in seeds
                ]
            )
            return e * (self.prior.sd * scale)
        if style == "multiplier":
            if counts is None or counts.shape[1] != len(mu) or len(counts) < 2:
                raise ValueError("Expected generated cell counts")
            x = expression(pad(counts)).astype(float)
            signs = np.stack(
                [
                    np.random.default_rng([20802, int(seed)]).choice(
                        [-1.0, 1.0], len(x)
                    )
                    for seed in seeds
                ]
            )
            return (
                (signs - signs.mean(1, keepdims=True))
                @ x
                / np.sqrt(len(x) * (len(x) - 1))
            )
        if style == "poisson":
            return np.stack(
                [self.prior.draw(self.codec, mu, int(seed)) for seed in seeds]
            )
        raise ValueError("Unknown innovation style")

    def draw(self, mu, style, seeds, amount=1.0, counts=None, steps=20):
        if not 0 <= amount <= 2:
            raise ValueError("Need valid standard deviation multiplier")
        y = self.innovations(mu, style, seeds, counts) * amount
        if style == "poisson":
            return (mu + y).clip(0, 9.211)
        return (mu + self.symmetric(mu, y, steps)).clip(0, 9.211)

    @classmethod
    def fit(cls, model, training):
        return cls(model.field.codec.model.codec, Innovations.fit(model, training))
