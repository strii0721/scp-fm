"""Conservative integer readout for cell-wise composition quantiles."""

import numpy as np

from src.nn.pop_fm.beta.compact.composition import pointwise


def assignments(values, target):
    if (
        values.shape != target.shape
        or values.ndim != 2
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected ordered quantiles per statistic")
    order = np.argsort(values, axis=0, kind="stable")
    goal = np.empty_like(target)
    np.put_along_axis(goal, order, target, axis=0)
    return goal


def matched(cost, delta):
    """Opposite moves of the same magnitude. Return disjoint gene pairs."""
    r, c = np.nonzero((abs(delta) <= 8) & (delta != 0))
    d = delta[r, c]
    group = 9 * r + abs(d)
    ids = []
    for side in [d > 0, d < 0]:
        j = np.flatnonzero(side)
        q = j[np.lexsort((cost[r[j], c[j]], group[j]))]
        ids.append((q, np.bincount(group[j], minlength=9 * len(cost))))
    counts = np.minimum(ids[0][1], ids[1][1])
    left, right = [
        q[(np.arange(len(q)) - (np.cumsum(s) - s)[group[q]]) < counts[group[q]]]
        for q, s in ids
    ]
    ix = r[left]
    u, v = c[left], c[right]
    good = cost[ix, u] + cost[ix, v] < -1.0e-12
    return ix[good], u[good], v[good]


def adjust(
    counts,
    axes,
    profile,
    z,
    seed=17,
    strength=1.0,
    sweeps=1,
    block=256,
    *,
    group_size=None,
    initial=None,
):
    """Refine a projected population, keeping every row sum and column multiset.

    Each candidate pair exchanges the counts in two columns of two cells. The
    linearized per-column cost proposes pairs. Actual block progress is then
    checked at fixed total depth including all interactions.
    """
    n, g = counts.shape
    d = len(profile.center)
    k = axes.shape[1]
    if (
        counts.dtype.kind not in "iu"
        or min(n, d, k) < 1
        or g not in (d, d + 1)
        or axes.shape[0] != g
        or np.any(counts < 0)
        or counts.max() > np.iinfo(np.int32).max
    ):
        raise ValueError("Unexpected counts or projection")
    if not np.isfinite(strength) or strength < 0 or block < 2 or sweeps < 0:
        raise ValueError("Invalid solver settings")
    y = counts.astype(np.int32, copy=True)
    depth = y.sum(1, dtype=float)
    if not (depth > 0).all():
        raise ValueError("Empty library")
    multiplier = 10000.0 / depth
    v = profile.values(np.log1p(y[:, :d] * multiplier[:, None]))
    ranks = v
    if initial is not None:
        if initial.shape != counts.shape or not np.array_equal(initial.sum(1), depth):
            raise ValueError(
                "Initial marginal counts do not have the same library sizes"
            )
        ranks = profile.values(np.log1p(initial[:, :d] * multiplier[:, None]))
    goal = assignments(ranks, profile.quantiles(z, n))
    u = np.ascontiguousarray(axes, dtype=float) / np.sqrt(k)
    scale = np.sqrt(strength / len(profile.indices)) / profile.scale
    e = np.column_stack([np.zeros((n, k)), (v - goal) * scale])
    trace = [float(np.square(e).sum() / n)]
    rng = np.random.default_rng([16003, seed])
    order = depth.argsort(kind="stable")
    size = 32
    if group_size is not None:
        from src.nn.pop_fm.beta.cross_moments import canonical_groups

        size = group_size
        order = canonical_groups(depth, size)
    for it in range(sweeps):
        perm = rng.permutation(d)
        for start in range(0, d, block):
            cols = perm[start : start + block]
            # Mix within overlapping groups of neighboring library sizes.
            sh = order.copy()
            cut = (
                0
                if it == 0 or group_size is not None
                else min(n, 2 * int(rng.integers(16)))
            )
            end = cut + (n - cut) // size * size
            rng.shuffle(sh[:cut])
            if end > cut:
                sh[cut:end] = rng.permuted(
                    sh[cut:end].reshape(-1, size), axis=1
                ).ravel()
            rng.shuffle(sh[end:])
            a, b = sh[: 2 * (n // 2)].reshape(-1, 2).T
            if not len(a):
                break
            xa = y[a[:, None], cols]
            xb = y[b[:, None], cols]
            w = u[cols]
            norm = (w * w).sum(-1)
            center = profile.center[cols]
            weight = profile.weight[cols]

            def proposal(row, left, right):
                cur = np.log1p(left * multiplier[row, None])
                alt = np.log1p(right * multiplier[row, None])
                h = alt - cur
                cost = h * (2 * (e[row, :k] @ w.T) + h * norm)
                changes = []
                for j, index in enumerate(profile.indices):
                    if index == 0:
                        step = (right != 0).astype(float) - (left != 0)
                    else:
                        step = pointwise(alt, center, weight, index) - pointwise(
                            cur, center, weight, index
                        )
                    step *= scale[j] / d
                    changes.append(step)
                    cost += step * (2 * e[row, k + j, None] + step)
                return cost, h, changes

            ca, da, ha = proposal(a, xa, xb)
            cb, db, hb = proposal(b, xb, xa)
            ix, r, s = matched(ca + cb, xb - xa)
            if not len(ix):
                continue
            choice = np.zeros_like(ca)
            choice[ix, r] = 1
            choice[ix, s] = 1

            def change(delta, changes):
                return np.column_stack(
                    [(delta * choice) @ w, *[(q * choice).sum(1) for q in changes]]
                )

            va = change(da, ha)
            vb = change(db, hb)
            good = ((2 * e[a] + va) * va + (2 * e[b] + vb) * vb).sum(1) < -1.0e-12
            active = good[ix]
            for j in (r[active], s[active]):
                i = ix[active]
                y[a[i], cols[j]] = xb[i, j]
                y[b[i], cols[j]] = xa[i, j]
            e[a[good]] += va[good]
            e[b[good]] += vb[good]
        trace.append(float((e * e).sum() / n))
    if not np.array_equal(depth, y.sum(1)) or np.any(np.diff(trace) > 1.0e-10):
        raise ArithmeticError("Integer solver violated invariants")
    return y, np.array(trace)
