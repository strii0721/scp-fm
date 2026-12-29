"""Use independent cell-flow draws before constrained integer realization."""

from dataclasses import dataclass, replace

import numpy as np

from src.nn.pop_fm.beta.local.readout import complete
from src.nn.pop_fm.beta.compact.switches import adjust


@dataclass
class Factors:
    """No fitted row is used. The original bank size only aligns random streams."""

    prior: object
    samples: np.ndarray | None

    def draw(self, n, seed, transform):
        shape = self.prior.factors.shape
        blank = np.broadcast_to(np.zeros((1, shape[1]), dtype="f"), shape)
        template = replace(self.prior, factors=blank)

        def project(a):
            return transform(a if self.samples is None else self.samples)

        return template.draw(n, seed, mode="normal", transform=project)


def decode(m, z, net, seed=17, *, n=128, tail=False, sweeps=4, steps=16):
    """Generate a population with a frozen score flow and fixed count constraints."""
    if net is None and tail:
        raise ValueError("Need score samples to replace the tail")
    full, h, _ = m.targets(z)
    r = m.codec.reader(h, seed, n)
    sample = None
    if net is not None:
        y = net.draw(m, z, seed, n, steps).astype(float)
        sample = net.factors.transform(y)
        if sample.shape != (n, 50) or not np.isfinite(sample).all():
            raise ArithmeticError("Invalid sampled cell factors")
    r.hurdle = Factors(r.hurdle, sample)
    a = r.marginal(full)

    def projection(current, depth):
        q, c = r.basis.moments(full)
        return q + complete(r.goal, y[:, 2:], c)

    b = r.shape(a, full, sweeps, projection=projection if tail else None)
    return adjust(b, r.basis.axes, m.chart.profile, m.profile_at(z), seed, 0.1, 1)[0]
