"""A calibrated independent row readout without a neural per-cell sampler."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.compact.cell_scores import FactorMap, values
from src.nn.pop_fm.beta.compact.independent import Distribution, draw_noise, quantile_table


@dataclass(frozen=True)
class Gaussian:
    factors: FactorMap
    scale: np.ndarray

    @classmethod
    def fit(cls, m, bg, rows):
        if len(rows) != len(m.field.codec.readout.factors):
            raise ValueError("Expect the same control cells used to fit the rank model")
        parts = [values(m.codec.basis, bg[j : j + 256]) for j in range(0, len(bg), 256)]
        a = np.concatenate(parts)
        op = FactorMap.fit(a[rows], m.field.codec.readout.factors)
        if (
            np.max(np.abs(op.transform(a[rows]) - m.field.codec.readout.factors))
            > 0.003
        ):
            raise ValueError("Training control and factor rows must match")
        return cls(
            FactorMap(op.center.astype("f"), op.matrix.astype("f")),
            a.std(0).astype("f"),
        )

    @classmethod
    def load(cls, file):
        with np.load(file) as f:
            return cls(
                FactorMap(f["center"].astype("f"), f["matrix"].astype("f")),
                f["scale"].astype("f"),
            )

    def save(self, file):
        np.savez(
            file,
            center=self.factors.center,
            matrix=self.factors.matrix,
            scale=self.scale,
        )

    def __post_init__(self):
        if (
            self.factors.center.shape != (50,)
            or self.factors.matrix.shape != (50, 50)
            or self.scale.shape != (50,)
            or not np.all(self.scale > 0)
        ):
            raise ValueError("Expected parameters of the 50-variable observation model")
        for v in (self.factors.center, self.factors.matrix, self.scale):
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite observation parameters")


class IndependentReader:
    def __init__(self, m, normal, steps=1):
        if not isinstance(normal, Gaussian) or steps < 0 or not isinstance(steps, int):
            raise ValueError(
                "Expected fitted cell parameters and nonnegative iterations"
            )
        self.model = m
        self.normal = normal
        self.steps = steps
        self.table = quantile_table(m.field.codec.readout.table)

    def __getattr__(self, key):
        return getattr(self.model, key)

    def distribution(self, z):
        return Distribution.of(
            self.model, self.normal, z, use_flow=False, align=True, carry=True
        )

    def decode(self, z, seed=17, n=128):
        return self.distribution(z).counts(
            draw_noise(n, len(self.model.genes), seed), self.table, steps=self.steps
        )

    def predict(self, x, target, seed=17, n=128):
        z = self.model.coordinates(self.model.encode(x))
        ctx = tuple(a[0] for a in self.model.prepare([target]))
        y = self.model.transport(z, ctx)
        return self.decode(y, seed, n), z, y
