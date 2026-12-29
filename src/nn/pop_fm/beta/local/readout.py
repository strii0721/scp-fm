"""Decode locally weighted shape statistics after inversion of an endpoint."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.local import JointShape
from src.nn.pop_fm.beta.cross_moments import exchange, power
from src.nn.pop_fm.beta.full_panel import match_moves, pad
from src.nn.pop_fm.beta.copula import ConditionalDecoder
from src.nn.scp_fm.log_chart import aligned_lift
from src.nn.scp_fm.upsilon import Upsilon


def standard(shape, basis, full):
    q, cov = basis.moments(full)
    ix = np.r_[-1, np.arange(7)]
    center = np.r_[full[basis.width - 2], q[:7]]
    return (center - shape.offset) / shape.scale, cov[np.ix_(ix, ix)] / np.outer(
        shape.scale, shape.scale
    )


def complete(points, raw, goal):
    """Complete the remaining projections given depth and seven solved scores."""
    t = points - points.mean(0)
    idx = np.r_[-1, np.arange(7)]
    w = goal[np.ix_(idx, idx)]
    bet = power(w, -1.0, 1e-8) @ goal[idx, 7:-1]
    rest = goal[7:-1, 7:-1] - bet.T @ w @ bet
    v = raw[:, 7:].astype(float)
    v -= v.mean(0)
    v -= t @ np.linalg.lstsq(t, v, rcond=1e-7)[0]
    cur = v.T @ v / len(v)
    root = power(cur, 0.5, 1e-8)
    inv = power(cur, -0.5, 1e-8)
    op = inv @ power(root @ rest @ root, 0.5) @ inv
    return np.column_stack([t[:, 1:], t @ bet + v @ op])


class JointReadout:
    def __init__(
        self, hurdle, basis, shape, features, mode, n=128, seed=17, iterations=48
    ):
        if n <= 49 or n > 10000:
            raise ValueError("The full covariance readout needs more than 49 cells")
        self.hurdle = hurdle
        self.basis = basis
        self.spec = shape
        self.features = features
        self.mode = mode
        self.n = n
        self.seed = seed
        self.iterations = iterations

    def marginal(self, z):
        s = self.spec
        a, c = standard(s, self.basis, z)

        def adjust(h):
            u = h @ s.from_factors
            y = s.solve(u, a, c, self.features, self.mode, self.iterations)
            self.goal = y * s.scale + s.offset
            return h + (y - u) @ np.linalg.pinv(s.from_factors, rcond=1e-8)

        ranks = self.hurdle.draw(self.n, self.seed, transform=adjust)
        ranks.ld = self.goal[:, 0]
        return ConditionalDecoder(self.basis, ranks, self.seed).marginal(z)

    def shape(self, y, z, sweeps=4, strata="fixed", *, projection=None):
        q, cov = self.basis.moments(z)
        a = pad(y)
        current = self.basis.projected(a).astype(float)
        goal = complete(self.goal, current, cov) + q
        if projection is not None:
            goal = projection(goal, self.goal[:, 0])
            if goal.shape != current.shape or not np.isfinite(goal).all():
                raise ValueError("Invalid higher-order score target")
        result, trace = exchange(
            a,
            self.basis.axes,
            current - goal,
            self.seed,
            sweeps,
            True,
            balance=match_moves,
            block=256,
            strata=strata,
        )
        if np.any(result[:, -1] != 0) or np.any(np.diff(trace) > 1e-8):
            raise ArithmeticError("Invalid count exchange")
        return result[:, :-1]

    def decode(self, z, sweeps=4, strata="fixed"):
        return self.shape(self.marginal(z), z, sweeps, strata)


@dataclass
class Chi:
    shared: Upsilon
    stats: JointShape
    mode: str = "local"

    @property
    def width(self):
        return self.shared.model.chart.width + 256

    @property
    def basis(self):
        return self.shared.model.codec.basis

    def encode(self, x):
        z = self.shared.model
        main = z.cross.take(z.codec.encode(x))
        v = self.stats.vector(self.stats.project(x, self.basis), self.mode)
        return np.r_[main, v].astype("f")

    def lift(self, z):
        if z.shape != (self.width,) or not np.isfinite(z).all():
            raise ValueError("Invalid endpoint")
        d = self.shared.model
        return aligned_lift(d.codec, d.cross.expand(z[:-256])), z[-256:].astype(float)

    def reader(self, h, seed=17, n=128):
        return JointReadout(
            self.shared.readout, self.basis, self.stats, h, self.mode, n, seed
        )

    def decode(self, z, seed=17, n=128, sweeps=4, strata="fixed"):
        full, h = self.lift(z)
        return self.reader(h, seed, n).decode(full, sweeps, strata)
