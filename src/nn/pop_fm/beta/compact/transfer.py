"""Separate loss of condition means from loss of the sampled population."""

import numpy as np

metrics = (
    "n",
    "mse",
    "bias2",
    "var_error",
    "var_real",
    "var_read",
    "cov",
    "mae",
    "bias_mae",
    "signal",
)


def breakdown(x, y, control):
    """Per-coordinate contributions, before summing within fixed gene groups."""
    if (
        x.shape != y.shape
        or x.ndim != 3
        or x.shape[1] < 2
        or control.shape != (x.shape[-1],)
    ):
        raise ValueError("Expected condition by resample by feature and a control mean")
    x, y = x.astype(float), y.astype(float)
    n = x.shape[1]
    err = y - x
    a, b = x.mean(1), y.mean(1)
    vx = x.var(1, ddof=1)
    vy = y.var(1, ddof=1)
    v = err.var(1, ddof=1)
    sq = (err**2).mean(1)
    bias = (b - a) ** 2 - v / n
    cov = ((x - a[:, None]) * (y - b[:, None])).sum(1) / (n - 1)
    np.testing.assert_allclose(bias + v, sq, atol=1e-11)
    np.testing.assert_allclose(vx + vy - 2 * cov, v, atol=1e-11)
    return np.stack(
        (
            np.ones_like(v),
            sq,
            bias,
            v,
            vx,
            vy,
            cov,
            abs(err).mean(1),
            abs(err.mean(1)),
            (a - control) ** 2 - vx / n,
        ),
        -1,
    )


def contributions(x, y, control, idx, groups):
    a = breakdown(x, y, control)
    direct = a[np.arange(len(x)), idx]
    all_genes = a.sum(1)
    parts = [all_genes, direct, all_genes - direct]
    for cols in groups.values():
        parts.append(a[:, cols].sum(1))
    return np.stack(parts, 1)


def groups(b):
    n = len(b.avg)
    which = np.argsort(b.avg, kind="stable")
    by_size = np.array_split(which, 4)
    group = {f"q{k + 1}": ix for k, ix in enumerate(by_size)}
    a = b.order[b.order < n]
    np.testing.assert_array_equal(np.sort(a), np.arange(n))
    return dict(
        **group, exact=a[: b.exact], mixed=a[b.exact : b.limit], absent=a[b.limit :]
    )
