"""Within-library integer refinement for population moment decoders."""

import numpy as np


def _cheapest(c, cap):
    if cap < len(c):
        j = np.argpartition(c, cap - 1)[:cap]
        return j[np.argsort(c[j], kind="stable")]
    return np.argsort(c, kind="stable")


def refine(
    counts,
    axes,
    moments,
    seed=17,
    *,
    detection=0.1,
    second=0.25,
    displacement=16.0,
    positive=False,
    passes=1,
    cap=128,
    anchor="initial",
    location=0.0,
):
    """Improve decoded marginals without changing the size of any library.

    No source residuals, labels or reference cells. The first 3*g entries
    of moments are averages of log1p(CP10K), detection and squared log1p.
    Use per-gene costs to propose moves and recompute all interactions in
    projected space before accepting the best joint prefix. The optimum
    depends on the integer starting point and the order of cell visits.
    Optional location cost measures the projected sum relative to the
    initial integer population or to the decoded moment target.
    """
    a = np.asarray(counts)
    w = np.asarray(axes, dtype=float, order="C")
    t = np.asarray(moments, dtype=float)
    if (
        a.ndim != 2
        or min(a.shape) < 1
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or a.max() > np.iinfo(np.int32).max
        or w.ndim != 2
        or w.shape[0] != a.shape[1]
        or w.shape[1] < 1
        or not np.isfinite(w).all()
        or t.ndim != 1
        or len(t) < 3 * a.shape[1]
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid counts, projection or moments")
    h = np.array([detection, second, displacement, location])
    if (
        not np.isfinite(h).all()
        or min(h) < 0
        or not isinstance(passes, (int, np.integer))
        or passes < 0
        or not isinstance(cap, (int, np.integer))
        or cap <= 0
        or anchor not in ("initial", "target")
    ):
        raise ValueError("Invalid solver parameters")
    y = a.astype(np.int32, copy=True)
    n, g = y.shape
    depth = y.sum(1)
    if np.any(depth < 1):
        raise ValueError("Empty library")
    s = 1e4 / depth
    goal = n * t[: 3 * g].reshape(3, g)
    x = np.log1p(y * s[:, None])
    x0 = x.copy()
    row_norm = (w * w).sum(1)
    rng = np.random.default_rng([16703, seed])

    def evaluate():
        e = np.stack([x.sum(0), (y != 0).sum(0), (x * x).sum(0)]) - goal
        b = (x - x0) @ w
        drift = b.sum(0) if anchor == "initial" else e[0] @ w
        return (
            e,
            b,
            drift,
            float(
                (e[0] @ e[0])
                + detection * (e[1] @ e[1])
                + second * (e[2] @ e[2])
                + displacement * np.square(b).sum()
                + location * (drift @ drift)
            ),
        )

    errors, projected, drift, loss = evaluate()
    trace = [loss]
    moves = []
    for _ in range(passes):
        em, ep, er = errors
        changed = 0
        for i in rng.permutation(n):
            row = y[i]
            u = x[i]
            pc = projected[i]
            # Each column has two possible single-molecule changes.
            up = np.log1p((row.astype(float) + 1) * s[i])
            dn = np.log1p(np.maximum(row - 1, 0) * s[i])
            dm = up - u
            dr = dm * (up + u)
            dp = row == 0
            nm = dn - u
            nr = nm * (dn + u)
            npop = row == 1
            inc = (
                dm * (2 * em + dm)
                + second * dr * (2 * er + dr)
                + detection * dp * (2 * ep + 1)
            )
            dec = (
                nm * (2 * em + nm)
                + second * nr * (2 * er + nr)
                + detection * npop * (1 - 2 * ep)
            )
            linear = 2 * (w @ pc) if pc.any() else 0.0
            ci = inc + displacement * dm * (linear + dm * row_norm)
            cd = dec + displacement * nm * (linear + nm * row_norm)
            if location:
                bias = 2 * (w @ drift)
                ci += location * dm * (bias + dm * row_norm)
                cd += location * nm * (bias + nm * row_norm)
            cd[row <= int(positive)] = np.inf
            ci[row == np.iinfo(np.int32).max] = np.inf
            if positive:
                ci[dp] = np.inf
            # Simultaneous moves touch every selected column only once.
            ok = ci <= cd
            ci[~ok] = np.inf
            cd[ok] = np.inf
            j = _cheapest(ci, cap)
            k = _cheapest(cd, cap)
            m = int(np.sum(ci[j] + cd[k] < -1e-12))
            if not m:
                continue
            j, k = j[:m], k[:m]
            shifts = np.cumsum(dm[j, None] * w[j] + nm[k, None] * w[k], axis=0)
            delta = np.cumsum(inc[j] + dec[k]) + displacement * (
                shifts * (2 * pc + shifts)
            ).sum(1)
            if location:
                delta += location * (shifts * (2 * drift + shifts)).sum(1)
            stop = int(delta.argmin())
            if delta[stop] >= -1e-10:
                continue
            j, k = j[: stop + 1], k[: stop + 1]
            row[j] += 1
            row[k] -= 1
            em[j] += dm[j]
            em[k] += nm[k]
            er[j] += dr[j]
            er[k] += nr[k]
            ep[j] += dp[j]
            ep[k] -= npop[k]
            u[j] = up[j]
            u[k] = dn[k]
            pc += shifts[stop]
            drift += shifts[stop]
            changed += len(j)
        errors, projected, drift, loss = evaluate()
        if loss > trace[-1] + 1e-8 or (changed and loss >= trace[-1]):
            raise ArithmeticError("Integer refinement increased the objective")
        trace.append(loss)
        moves.append(changed)
        if not changed:
            break
    if not np.array_equal(depth, y.sum(1)) or y.min() < 0:
        raise ArithmeticError("Integer refinement changed a library")
    return y, np.asarray(trace), np.asarray(moves, dtype=int)
