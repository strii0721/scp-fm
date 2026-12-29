"""Additive count-population features with a marginal-preserving integer decoder.

The basis is learned once from training cells. No per-batch anchors or target
indices are passed to the decoder. The last count column is the outside panel.
"""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.template import Template, expression
from src.nn.pop_fm.beta.template import encode as marginals


def power(a, exponent, floor=0.0):
    eig, q = np.linalg.eigh((a + a.T) / 2)
    return (q * np.maximum(eig, floor) ** exponent) @ q.T


def recolor(y, depth, goal, mix=1.0):
    """Target centered covariance; keep depth fixed and move orthogonal residuals."""
    t = depth - depth.mean()
    v = np.mean(t * t)
    x = y - y.mean(0)
    n = len(y)
    initial = np.column_stack((x, t))
    goal = mix * goal + (1 - mix) * (initial.T @ initial / n)
    if v > 1e-10:
        x -= np.outer(t, t @ x / (n * v))
        # Use standardized depth for a feasible covariance after rounding.
        b = goal[:-1, -1] / np.sqrt(max(1e-10, goal[-1, -1]))
        fixed = np.outer(t / np.sqrt(v), b)
        cov = goal[:-1, :-1] - np.outer(b, b)
    else:
        fixed = np.zeros_like(x)
        cov = goal[:-1, :-1]
    # Closest linear coupling for centered, whitenable coordinates.
    cur = x.T @ x / n
    scale = max(np.trace(cur) / len(cur) * 1e-6, 1e-8)
    root = power(cur, 0.5, scale)
    inv = power(cur, -0.5, scale)
    op = inv @ power(root @ cov @ root, 0.5) @ inv
    return x @ op + fixed


@dataclass(frozen=True)
class Basis:
    center: np.ndarray
    axes: np.ndarray
    log_depth: float

    @property
    def width(self):
        return 3 * len(self.center) + 2

    @property
    def size(self):
        k = self.axes.shape[1] + 1
        return self.width + k * (k + 1) // 2 - 1

    def projected(self, counts):
        return (expression(counts) - self.center) @ self.axes

    def encode(self, counts):
        m = marginals(counts)
        y = self.projected(counts).astype(float)
        ld = np.log(counts.sum(1, dtype=float)) - self.log_depth
        f = np.column_stack((y, ld))
        h = f.T @ f / len(f)
        return np.r_[m, h[np.triu_indices(h.shape[0])][:-1]].astype("f")

    def moments(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != (self.size,) or not np.isfinite(z).all():
            raise ValueError("Expected one finite population code")
        m = z[: len(self.center)]
        q = (m - self.center) @ self.axes
        l, l2 = z[self.width - 2 : self.width]
        k = len(q) + 1
        raw = np.zeros((k, k))
        i, j = np.triu_indices(k)
        raw[i, j] = raw[j, i] = np.r_[
            z[self.width :], l2 - 2 * self.log_depth * l + self.log_depth**2
        ]
        u = np.r_[q, l - self.log_depth]
        return q, raw - np.outer(u, u)

    def decode(self, z, control, seed=17, sweeps=2, mix=1.0, return_path=False):
        """Draw an initial integer support exclusively from a training control bank."""
        y = Template(control, seed).decode(z[: self.width])
        return self.refine(y, z, seed, sweeps, mix, return_path)

    def refine(self, initial, z, seed=17, sweeps=2, mix=1.0, return_path=False):
        """Pairwise swaps preserve every panel count histogram and each cell depth."""
        if not (0 <= mix <= 1) or sweeps < 0:
            raise ValueError("Invalid mixing or sweep count")
        q, cov = self.moments(z)
        if initial.ndim != 2 or initial.dtype.kind not in "ui" or np.any(initial < 0):
            raise ValueError("Invalid count support")
        depth = initial.sum(1, dtype=float)
        y = self.projected(initial).astype(float)
        aim = recolor(y, np.log(depth), cov, mix) + q
        return exchange(initial, self.axes, y - aim, seed, sweeps, return_path)


def canonical_groups(depth, size):
    """Sort cells by index within fixed neighborhoods of close library size."""
    if size < 2 or size % 2 or size > len(depth) or np.asarray(depth).ndim != 1:
        raise ValueError(
            "Expected an even group size between two and the population size"
        )
    order = np.argsort(depth, kind="stable")
    last = len(order) // size * size
    order[:last] = np.sort(order[:last].reshape(-1, size), axis=1).ravel()
    order[last:] = np.sort(order[last:])
    return order


def exchange(
    counts,
    axes,
    error,
    seed,
    sweeps,
    return_path,
    balance=None,
    block=96,
    *,
    strata="fixed",
    observe=None,
    group_size=None,
):
    """Block coordinate descent on squared projection error, using integer swaps."""
    n, g = len(counts), len(axes)
    rng = np.random.default_rng(seed)
    panel = counts[:, :-1].astype(np.int32, copy=True)
    other = counts[:, -1].astype(np.int64, copy=True)
    depth = counts.sum(1, dtype=float)
    scale = 10000 / depth
    u = np.ascontiguousarray(axes, dtype=float)
    norm = (u * u).sum(1)
    e = error.astype(float, copy=True)
    trace = [np.mean(e * e)]
    if strata not in ("fixed", "overlap", "global"):
        raise ValueError("Unknown matching strategy")
    # A fresh matching within neighboring depth strata for every block.
    order = depth.argsort()
    size = max(2, min(32, n // 2 * 2))
    if group_size is not None:
        if strata != "fixed":
            raise ValueError("Canonical groups must stay fixed")
        size = group_size
        order = canonical_groups(depth, size)
    for _ in range(sweeps):
        perm = rng.permutation(g)
        for start in range(0, g, block):
            cols = perm[start : start + block]
            shuffle = order.copy()
            if strata == "global":
                rng.shuffle(shuffle)
            else:
                cut = 0 if strata == "fixed" else 2 * int(rng.integers(size // 2))
                lim = cut + (n - cut) // size * size
                if cut:
                    rng.shuffle(shuffle[:cut])
                shuffle[cut:lim] = rng.permuted(
                    shuffle[cut:lim].reshape(-1, size), axis=1
                ).ravel()
                rng.shuffle(shuffle[lim:])
            a, b = shuffle[: n // 2 * 2].reshape(-1, 2).T
            aa, bb = a[:, None], b[:, None]
            xa, xb = panel[aa, cols], panel[bb, cols]
            da = np.log1p(xb * scale[aa]) - np.log1p(xa * scale[aa])
            db = np.log1p(xa * scale[bb]) - np.log1p(xb * scale[bb])
            w = u[cols]
            cost = (
                2 * ((e[a] @ w.T) * da + (e[b] @ w.T) * db)
                + (da**2 + db**2) * norm[cols]
            )
            ok = cost < -1e-10
            if balance is not None:
                ok = balance(cost, xb - xa, ok)
            dx = np.sum((xb - xa) * ok, axis=1)
            step_a = (da * ok) @ w
            step_b = (db * ok) @ w
            # Reject the whole block if simultaneous changes increase loss.
            change = ((2 * e[a] + step_a) * step_a + (2 * e[b] + step_b) * step_b).sum(
                1
            )
            good = (change < 0) & (dx <= other[a]) & (-dx <= other[b])
            ok &= good[:, None]
            ii, jj = np.nonzero(ok)
            panel[a[ii], cols[jj]] = xb[ii, jj]
            panel[b[ii], cols[jj]] = xa[ii, jj]
            other[a] -= dx * good
            other[b] += dx * good
            e[a] += step_a * good[:, None]
            e[b] += step_b * good[:, None]
        trace.append(np.mean(e * e))
        if observe is not None:
            observe(len(trace) - 1, panel, trace[-1])
    output = np.column_stack((panel, other)).astype(np.int32)
    return (output, np.array(trace)) if return_path else output
