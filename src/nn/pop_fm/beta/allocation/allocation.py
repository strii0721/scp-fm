"""Train residual measurement density on control noise and synthetic innovations."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from src.nn.pop_fm.beta.allocation import Constrained, rank_genes
from src.nn.pop_fm.beta.sparse import frame, posterior

RANKS = np.array([0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64])


def optimum(loss, budget, ranks=RANKS):
    """Exact separable integer resource allocation, not a greedy marginal rule."""
    if (
        loss.ndim != 2
        or loss.shape[1] != len(ranks)
        or not np.isfinite(loss).all()
        or budget < 0
        or budget > len(loss) * max(ranks)
        or np.min(ranks) < 0
    ):
        raise ValueError("Invalid budget problem")
    step = int(np.gcd.reduce(np.asarray(ranks, int)))
    if step == 0 or budget % step:
        raise ValueError("Unattainable dimension")
    q = budget // step
    prev = np.full(q + 1, np.inf)
    prev[0] = 0
    back = np.empty((len(loss), q + 1), np.int16)
    for i, row in enumerate(loss):
        cur = np.full_like(prev, np.inf)
        for j, r in enumerate(ranks // step):
            if r > q:
                continue
            candidate = prev[: q + 1 - r] + row[j]
            better = candidate < cur[r:]
            cur[r:][better] = candidate[better]
            back[i, r:][better] = j
        prev = cur
    if not np.isfinite(prev[q]):
        raise ValueError("No feasible allocation")
    assignment = np.zeros(len(loss), int)
    k = q
    for i in reversed(range(len(loss))):
        v = int(ranks[back[i, k]])
        assignment[i] = v
        k -= v // step
    assert k == 0
    return assignment


def loss_table(b, controls, ordering, seed=14001, rows=384, *, operator=frame):
    g = len(b.avg)
    order = rank_genes(b, ordering)[: g // 64 * 64]
    rng = np.random.default_rng(seed)
    # Retain training responses only through the existing fixed coordinate axes.
    means = controls[:, :g].astype(float)
    q = (means - b.basis.center) @ b.basis.axes
    center = b.predict(q, None)
    center += ((means - center) @ b.extra) @ b.extra.T
    e = (means - center) / b.noise
    take = rng.integers(len(means), size=rows)
    v = e[take][:, order].reshape(rows, -1, 64)
    ref = (center[take][:, order] / b.noise[order]).reshape(v.shape)
    sd = b.noise[order].reshape(-1, 64)
    # Cycle over all 64 genes with matched noise under a common range of shifts.
    if rows % 64 or rows < 192:
        raise ValueError("Need complete support cycles")
    j = np.concatenate([rng.permutation(64) for _ in range(rows // 64)])
    ix = (np.arange(rows)[:, None], np.arange(len(sd))[None, :], j[:, None])
    s = (ref[ix] + v[ix]).clip(0)
    fraction = np.arange(rows) // 64 % 3
    atten = np.asarray([0.45, 0.8, 0.97])[fraction, None]
    increase = np.asarray([0.5, 1.0, 2.0])[fraction, None]
    down = v.copy()
    down[ix] -= atten * s
    up = v.copy()
    up[ix] += increase * s
    noise = sd[np.arange(len(sd))[None, :], j[:, None]]

    def score(x, w):
        if not len(w):
            return np.zeros_like(x)
        if len(w) == 64:
            return x
        return posterior(x @ w.T, w, ref)

    # Per-block mean distortion, affected-coordinate error and spill-over.
    costs = []
    for k in RANKS:
        w = operator(int(k), 14002, 64)
        clean = score(v, w) - v
        a = score(down, w) - down
        c = score(up, w) - up
        costs.append(
            np.stack(
                [
                    ((clean * sd) ** 2).mean((0, 2)),
                    ((a[ix] * noise) ** 2).mean(0),
                    ((c[ix] * noise) ** 2).mean(0),
                    ((a * sd) ** 2).mean((0, 2)),
                    (abs(clean) * sd).mean((0, 2)),
                ],
                axis=1,
            )
        )
    return np.asarray(costs).transpose(1, 0, 2)


def allocation(cost, budget, trade):
    if not 0 <= trade <= 1 or cost.ndim != 3 or cost.shape[2] != 5:
        raise ValueError("Unexpected training cost")
    v = cost / cost[:, 0].mean(0).clip(1e-10)
    weights = np.array(
        [0.9 * (1 - trade), 0.8 * trade, 0.15 * trade, 0.05 * trade, 0.1 * (1 - trade)]
    )
    return optimum(v @ weights, budget)


@dataclass(frozen=True)
class Allocated(Constrained):
    ranks: np.ndarray | None = None

    @classmethod
    def build(cls, b, ordering, ranks, enforce=True):
        g = len(b.avg)
        ranks = np.asarray(ranks)
        if ranks.shape != (g // 64,) or not np.isin(ranks, RANKS).all():
            raise ValueError("One allowed rank per complete block")
        perm = np.argsort(-ranks, kind="stable")
        o = rank_genes(b, ordering)
        j = len(ranks) * 64
        reordered = np.r_[o[:j].reshape(-1, 64)[perm].ravel(), o[j:]]
        exact = int((ranks == 64).sum() * 64)
        end = int((ranks > 0).sum() * 64)
        return cls(
            b.ref,
            reordered,
            b.noise,
            end,
            frame(0, 14002, 64),
            frame(0, 14002, 64),
            exact,
            True,
            b.intercept,
            "posterior",
            b.extra,
            end,
            enforce,
            ranks[perm],
        )

    @cached_property
    def sections(self):
        start = self.exact
        blocks = []
        for k in RANKS[-2:0:-1]:
            width = int((self.ranks == k).sum() * 64)
            if width:
                blocks.append((start, start + width, frame(int(k), 14002, 64)))
                start += width
        if start != self.limit:
            raise ValueError("Inconsistent sparse residual allocation")
        return blocks
