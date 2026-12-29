"""Controlled propagation of rounding changes in conservative integer generation."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.local.readout import complete
from src.nn.pop_fm.beta.cross_moments import exchange
from src.nn.pop_fm.beta.full_panel import match_moves, pad
from src.nn.pop_fm.beta.compact.switches import adjust


@dataclass(frozen=True)
class Policy:
    group: int | None = None
    block: int = 256
    sweeps: int = 4
    composition: str = "final"

    def __post_init__(self):
        if self.group is not None and (self.group < 2 or self.group % 2):
            raise ValueError("Use an even group size")
        if (
            self.block < 2
            or self.sweeps < 0
            or self.composition not in ("off", "initial", "final")
        ):
            raise ValueError("Unknown count correction policy")


@dataclass
class Initial:
    counts: np.ndarray
    error: np.ndarray
    seed: int
    target: np.ndarray

    @classmethod
    def draw(cls, m, y, seed, n=128):
        if m.chart.op.ns:
            raise ValueError("Readout expects a non-spectral model")
        u, h, _ = m.targets(y)
        reader = m.codec.reader(h, seed, n)
        a = reader.marginal(u)
        q, cov = m.codec.basis.moments(u)
        current = m.codec.basis.projected(pad(a)).astype(float)
        goal = complete(reader.goal, current, cov) + q
        return cls(a, current - goal, seed, m.profile_at(y))

    def shape(self, m, policy):
        if not policy.sweeps:
            return self.counts
        y, trace = exchange(
            pad(self.counts),
            m.codec.basis.axes,
            self.error,
            self.seed,
            policy.sweeps,
            True,
            balance=match_moves,
            block=policy.block,
            group_size=policy.group,
        )
        if np.any(y[:, -1]) or np.any(np.diff(trace) > 1e-8):
            raise ArithmeticError("Invalid conservative shape assignment")
        return y[:, :-1]

    def finish(self, m, shape, policy):
        if policy.composition == "off":
            return shape
        return adjust(
            shape,
            m.codec.basis.axes,
            m.chart.profile,
            self.target,
            self.seed,
            0.1,
            1,
            policy.block,
            group_size=policy.group,
            initial=self.counts if policy.composition == "initial" else None,
        )[0]

    def decode(self, m, policy):
        return self.finish(m, self.shape(m, policy), policy)
