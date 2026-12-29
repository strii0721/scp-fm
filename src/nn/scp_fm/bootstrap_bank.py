"""Share *training* count resamples between endpoint maps with compatible fitted axes.

These arrays are intermediate training summaries. The network sees exactly
the measured coordinates, never the intermediate table or truth samples.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad


def pooled(model, x, indices, workers=1):
    if (
        indices.ndim != 2
        or indices.shape[1] != 128
        or indices.min() < 0
        or indices.max() >= len(x)
        or indices.dtype.kind not in "iu"
    ):
        raise ValueError("Expected valid integer sample rows of length 128")
    b = model.codec.basis
    profile = model.chart.profile
    stats = model.stats
    n, g = x.shape
    obs = np.empty((n, g), np.float32)
    w = np.empty((n, 49))
    comp = np.empty((n, len(profile.indices)))
    for i in range(0, n, 256):
        u = slice(i, i + 256)
        a = x[u]
        obs[u] = expression(pad(a))
        w[u, :48] = (obs[u] - b.center) @ b.axes
        w[u, 48] = np.log(a.sum(1, dtype=float)) - b.log_depth
        comp[u] = profile.values(obs[u])
    coords = (
        np.column_stack([w[:, 48] + b.log_depth, w[:, :7]]) - stats.offset
    ) / stats.scale
    tr = np.triu_indices(49)

    def encode(row):
        mean = obs[row].mean(0, dtype=np.float64)
        v = w[row]
        ld = v[:, -1] + b.log_depth
        tail = (v.T @ v / len(v))[tr][:-1]
        h = stats.vector(coords[row], "mixed")
        p = profile.profile(comp[row])
        return np.r_[mean, ld.mean(), ld @ ld / len(ld), tail, h, p].astype("f")

    if workers == 1:
        return np.stack([encode(row) for row in indices])
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(encode, indices)))


def measured(model, table):
    u = model.field.codec
    b = u.model.codec
    g = len(model.genes)
    if (
        table.shape[-1] != g + 1226 + 256 + 128
        or b.basis.axes.shape[1] != 48
        or model.chart.op.ns
        or model.chart.op.nm
    ):
        raise ValueError("Incompatible latent family")
    mean, tail, high, p = np.split(table, [g, g + 1226, g + 1226 + 256], axis=-1)
    enc = u.model.cross.take(b.combine(mean, tail))
    return np.concatenate([enc, u.hist.take(high), p], axis=-1).astype("f")


def coordinates(model, table, batch=256):
    x = table.reshape(-1, table.shape[-1])
    out = np.empty((len(x), model.width), np.float32)
    for i in range(0, len(x), batch):
        sl = slice(i, i + batch)
        out[sl] = model.coordinates(measured(model, x[sl]))
    if not np.isfinite(out).all():
        raise ArithmeticError("Non-finite velocity coordinates")
    return out.reshape(*table.shape[:-1], model.width)
