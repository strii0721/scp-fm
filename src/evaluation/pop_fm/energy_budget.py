"""Real-valued projection oracles for the empirical squared transport cost."""

import numpy as np


def optimal(total, captured):
    """Best assignment cost, matched energy cost, independent missing-energy cost."""
    s = np.asarray(captured).clip(0, total)
    return np.stack(
        [
            s / total,
            (total - s).clip(0) ** 0.5,
            np.sqrt(np.maximum(0, 2 * (total - np.sqrt(total * s)))),
            np.sqrt(2 * (total - s)),
        ],
        -1,
    )


def row_support(x, widths):
    """Keep the largest centered entries per row. Recenter, then optimize the common amplitude.

    Because the support pattern depends on each row, costs for the identity
    matching are feasible upper bounds, not a lower bound for all sparse codes.
    """
    n, g = x.shape
    total = np.square(x).sum() / n
    order = np.argsort(-(x * x), axis=1)
    values = np.take_along_axis(x, order, axis=1)
    left = 0
    sumcol = np.zeros(g)
    seen = 0.0
    result = []
    for right in widths:
        if not left < right <= g:
            raise ValueError("Need increasing, attainable widths")
        ids = order[:, left:right]
        v = values[:, left:right]
        sumcol += np.bincount(ids.ravel(), weights=v.ravel(), minlength=g)
        seen += np.square(v).sum() / n
        # mu(X)=0 so subtracting column means of Y leaves <X,Y> unchanged.
        energy = seen - (sumcol @ sumcol) / n**2
        proj = seen**2 / max(energy, 1.0e-10)
        result.append(optimal(total, proj))
        left = right
    return np.stack(result)


def metrics(f, axis, genes, widths):
    if f.ndim != 2 or not np.isfinite(f).all() or not np.all(f >= 0) or len(f) < 2:
        raise ValueError("Need a finite nonnegative population")
    x = f.astype(float) - f.mean(0, dtype=float)
    n, g = x.shape
    a = (x * x).mean(0)
    energy = a.sum()
    if not energy > 0:
        raise ValueError("Constant point cloud")
    w = np.asarray(widths)
    idx = w - 1
    if len(genes) != g or not np.array_equal(np.sort(genes), np.arange(g)):
        raise ValueError("Expected gene permutation")
    eig = np.linalg.eigvalsh(x @ x.T / n)[::-1].clip(0)
    u = x @ axis
    fixed = optimal(energy, np.cumsum((u * u).mean(0))[idx.clip(max=axis.shape[1] - 1)])
    fixed[w > axis.shape[1]] = np.nan
    return energy, np.stack(
        [
            fixed,
            optimal(energy, np.cumsum(eig)[idx.clip(max=n - 1)]),
            optimal(energy, np.cumsum(a[genes])[idx]),
            optimal(energy, np.cumsum(np.sort(a)[::-1])[idx]),
            row_support(x, w),
        ]
    )
