"""Apply a one-molecule constraint before rounding a population to integer counts."""

import numpy as np

from src.nn.pop_fm.beta.template import project
from src.nn.pop_fm.beta.full_panel import Decoder


def support_limit(mean, detection, depth, order):
    """Maximum feasible detection count for the proposed nested positive supports."""
    n = len(depth)
    single = np.log1p(10000 / np.asarray(depth, float))
    need = np.cumsum(single[order[::-1]], axis=0)
    budget = n * mean + 0.5 * np.median(single)
    cap = np.sum(need <= budget, axis=0)
    k = np.rint(detection * n).clip(0, n).astype(int)
    return k, np.minimum(cap, k)


class ConstrainedDecoder(Decoder):
    def feasible(self, z):
        marginal = project(z[: self.b.width].astype(float))
        ld = self.template.ld
        n = len(ld)
        target = (ld - ld.mean()) * (
            np.sqrt(max(0, marginal[-1] - marginal[-2] ** 2)) / max(ld.std(), 1e-8)
        ) + marginal[-2]
        depth = np.rint(np.exp(target.clip(1, 15))).astype(np.int64)
        m, p, v = np.split(marginal[:-2], 3)
        k, new = support_limit(m, p, depth, self.template.order)
        changed = new < k
        prob = new[changed] / n
        p[changed] = prob
        v[changed] = m[changed] ** 2 / np.maximum(prob, 1 / n) + prob * np.var(
            np.log1p(10000 / depth)
        )
        return marginal, changed, k - new

    def marginal(self, z):
        return super().marginal(self.feasible(z)[0])
