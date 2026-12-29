"""Full-panel integer readout with no unobserved count reservoir."""

import numpy as np

from src.nn.pop_fm.beta.template import Template, project
from src.nn.pop_fm.beta.cross_moments import exchange, recolor


def pad(counts):
    """Use the same full-library coordinate convention as Lambda, with outside mass zero."""
    return np.pad(counts, ((0, 0), (0, 1)))


def match_moves(cost, delta, eligible):
    """Select equal numbers of +/-k moves per cell pair, lowest cost first."""
    # The cap is computational, not a cap on the input counts.
    r, c = np.nonzero(eligible & (abs(delta) <= 32) & (delta != 0))
    d = delta[r, c]
    group = 33 * r + abs(d)
    pos = d > 0
    length = 33 * len(cost)
    plus = np.bincount(group[pos], minlength=length)
    minus = np.bincount(group[~pos], minlength=length)
    need = np.minimum(plus, minus)
    ok = np.zeros_like(eligible)
    for mask, count in [(pos, plus), (~pos, minus)]:
        idx = np.flatnonzero(mask)
        ix = idx[np.lexsort((cost[r[idx], c[idx]], group[idx]))]
        rank = np.arange(len(idx)) - (np.cumsum(count) - count)[group[ix]]
        pick = ix[rank < need[group[ix]]]
        ok[r[pick], c[pick]] = True
    return ok


def conserve(y, depth):
    """Allocate integer excess by largest remainder, keeping the nonzero support when feasible."""
    x = y.astype(np.int32, copy=True)
    depth = np.asarray(depth, dtype=np.int64)
    if np.any(depth < 1):
        raise ValueError("Positive target libraries required")
    # Handle inconsistent predicted support explicitly rather than inventing molecules.
    occ = (x > 0).sum(1)
    for j in np.flatnonzero(occ > depth):
        keep = np.argpartition(-x[j], depth[j] - 1)[: depth[j]]
        x[j] = 0
        x[j, keep] = 1
    active = x > 0
    if not np.all(active.any(1)):
        raise ValueError("No positive gene in predicted library")
    n = active.sum(1)
    weight = np.maximum(x - 1, 0)
    flat = weight.sum(1) == 0
    weight[flat] = active[flat]
    u = weight * ((depth - n) / weight.sum(1))[:, None]
    base = u.astype(np.int32)
    need = depth - n - base.sum(1)
    for j in np.flatnonzero(need):
        k = need[j]
        idx = np.argpartition(base[j] - u[j], k - 1)[:k]
        base[j, idx] += 1
    y = base + active
    if not np.array_equal(y.sum(1), depth):
        raise ArithmeticError("Integer projection failed")
    return y


class Decoder:
    def __init__(self, basis, control, seed=17):
        self.b = basis
        self.seed = seed
        self.template = Template(pad(control), seed)

    def marginal(self, z):
        z = project(z[: self.b.width].astype(float))
        y = self.template.decode(z)[:, :-1]
        ld = self.template.ld
        target = (ld - ld.mean()) * (
            np.sqrt(max(0, z[-1] - z[-2] ** 2)) / max(ld.std(), 1e-8)
        ) + z[-2]
        depth = np.rint(np.exp(target.clip(1, 15))).astype(np.int64)
        return conserve(y, depth)

    def shape(self, y, z, sweeps=1, mix=1.0, return_path=False, *, strata="fixed"):
        q, cov = self.b.moments(z)
        a = pad(y)
        scores = self.b.projected(a).astype(float)
        goal = recolor(scores, np.log(y.sum(1)), cov, mix) + q
        output, trace = exchange(
            a,
            self.b.axes,
            scores - goal,
            self.seed,
            sweeps,
            True,
            balance=match_moves,
            block=256,
            strata=strata,
        )
        if np.any(output[:, -1] != 0) or np.any(np.diff(trace) > 1e-8):
            raise ArithmeticError("Swaps changed total counts or increased cost")
        return (output[:, :-1], trace) if return_path else output[:, :-1]

    def decode(self, z, sweeps=1, mix=1.0):
        return self.shape(self.marginal(z), z, sweeps, mix)
