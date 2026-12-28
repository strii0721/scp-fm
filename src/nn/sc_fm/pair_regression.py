"""Target-held-out regression on gene-pair control features."""

import numpy as np

from src.nn.sc_fm.nu_condition import predict

families = ("single", "all", "expanded")
penalties = (0.01, 0.30)
settings = [(f, p) for f in families for p in penalties]
names = ["shared", "old"] + [
    f"{f}_{p}_{k}" for f, p in settings for k in ("alone", "plus", "mix")
]


def design(corr, stats, idx):
    if (
        corr.ndim != 3
        or corr.shape[-1] != 7
        or stats.shape != (corr.shape[1], 3)
        or len(idx) != len(corr)
    ):
        raise ValueError("Misaligned pair features")
    x = corr.astype("f")
    sd = stats[:, 1].astype("f")
    level = np.arcsinh(5 * stats[idx, 0]).astype("f")[:, None, None]
    a = x[:, :, [0, 2, 3]]
    b = np.sqrt(np.mean(x * x, axis=1, keepdims=True)).clip(1.0e-4)
    norm = x / b
    # Only the features of the query and fixed control statistics enter.
    parts = [x, 10 * a * abs(a), 10 * a * a, norm, level * a]
    out = np.concatenate(parts, axis=-1) * sd[None, :, None]
    out[np.arange(len(idx)), idx] = 0
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite design")
    return out


def solve(gram, rhs, dim, ridge):
    sd = np.diag(gram)[:dim].clip(1.0e-9) ** 0.5
    g = gram[:dim, :dim] / np.outer(sd, sd)
    return np.linalg.solve(g + ridge * np.eye(dim), rhs[:dim] / sd) / sd


def fit(fitidx, query, idx, weights, means, x, return_state=False):
    """Partition indices refer to query rows. Only training targets have outcomes."""
    if set(fitidx) & set(query) or not len(fitidx) or not len(query):
        raise ValueError("Need disjoint training and query conditions")
    selected = idx[fitidx]
    y = means[fitidx].astype(float)
    g = y.shape[1]
    w = weights[fitidx].astype(float)
    den = np.full(g, w.sum())
    den[selected] -= w
    if den.min() <= 0:
        raise ValueError("Insufficient training support")
    ii = np.arange(len(y))
    y[ii, selected] = 0
    common = (w @ y) / den
    y -= common
    y[ii, selected] = 0
    old = 0.5 * predict(
        None,
        means[fitidx],
        selected,
        y - y.mean(0),
        idx[query],
        "profile",
        "linear",
        3.0,
    )
    feat = x[fitidx]
    # The own-gene row was erased from x. Exclude it from the centering denominator.
    center = feat.sum(0, dtype=float)
    n = np.full(g, len(feat))
    n[selected] -= 1
    center = (center / n[:, None]).astype("f")
    dimensions = [1, 7, x.shape[-1]]
    gram = np.zeros((x.shape[-1], x.shape[-1]))
    rhs = np.zeros(x.shape[-1])
    for start in range(0, len(feat), 12):
        r = slice(start, start + 12)
        v = feat[r] - center
        v[np.arange(len(v)), selected[r]] = 0
        z = v.reshape(-1, x.shape[-1])
        gram += z.T @ z
        rhs += z.T @ y[r].reshape(-1).astype("f")
    coefs = np.zeros((len(settings), x.shape[-1]))
    for i, (family, p) in enumerate(settings):
        j = dimensions[families.index(family)]
        coefs[i, :j] = solve(gram, rhs, j, p)
    a = (x[query] - center) @ coefs.T.astype("f")
    predictions = [np.zeros_like(old), old]
    for value in np.moveaxis(a, -1, 0):
        predictions.extend([value, old + 0.5 * value, 0.5 * (old + value)])
    pred = np.stack(predictions)
    pred[:, np.arange(len(query)), idx[query]] = 0.0
    if return_state:
        return common, pred, y, center, coefs
    return common, pred, y


metrics = ["sse", "cos", "magnitude", "truth", "outside", "dot"]


def assess(response, pred, query_genes, rows):
    y = response.astype(float)
    y[np.arange(len(y)), query_genes] = 0
    dot = np.einsum("kij,ij->ki", pred, y)
    v = np.einsum("kij,kij->ki", pred, pred)
    w = (y**2).sum(1)[None, :] + np.zeros_like(v)
    r = rows @ rows.T
    k = pred @ rows.T
    inside = ((k @ np.linalg.pinv(r, hermitian=True)) * k).sum(-1)
    # Fraction outside training span is reported from summed energies.
    return np.stack(
        [
            v + w - 2 * dot,
            dot / np.sqrt(v * w).clip(1e-10),
            v,
            w,
            (v - inside).clip(0),
            dot,
        ],
        -1,
    )
