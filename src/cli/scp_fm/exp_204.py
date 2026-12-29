"""Precision and solver sensitivity from a flow endpoint to marginal and joint counts."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_195 import (
    load,
    panels,
    partition,
    root,
)
from src.cli.scp_fm.exp_195 import out as original
from src.cli.scp_fm.panel_eval import (
    describe,
    digest,
    draw_seed,
    env,
    jobs,
    score,
    source_rows,
)
from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.scp_fm.fluctuations import blocks

out = root.parent / "exp_204"
labels = [
    "endpoint",
    "relative",
    "mean",
    "variance",
    "zero",
    "marginal",
    "shape",
    "counts",
    "expression",
    "sw",
    "centered",
    "l2",
    "var",
    "zeros",
    "corr",
    "detected",
    "local",
    "cycle",
]


def rounded(y, sl):
    q = np.empty_like(y)
    for v in sl.values():
        w = max(abs(y[v]).max() / 127, 1e-30)
        q[v] = (y[v] / w).round().astype(np.int8) * w
    return q


def options(m, i, ctx, z, y):
    seed = draw_seed(i, 17, 0)
    scale = env["scale"]
    rng = np.random.default_rng([204, i])
    noise = rng.normal(size=len(y))
    noise *= np.linalg.norm(y) / np.linalg.norm(noise)
    other = env["control"][source_rows(i, 17, 1)]
    yield "repeat", y, seed
    yield "scale", ((y * scale).astype("f") / scale).astype("f"), seed
    yield "ulp", np.nextafter(y, np.where(noise > 0, np.inf, -np.inf).astype("f")), seed
    yield "half", y.astype("f2").astype("f"), seed
    yield "int8", rounded(y, blocks(m)), seed
    for value in (1e-4, 1e-3, 1e-2, 1e-1):
        yield f"noise_{value}", (y + value * noise).astype("f"), seed
    for n in (32, 64):
        yield f"steps_{n}", m.path(z, ctx, steps=n)[-1].astype("f"), seed
    yield "seed", y, draw_seed(i, 17, 1)
    yield "other", m.transport(m.coordinates(m.encode(other)), ctx), seed


def trace(m, y, seed):
    u, h, _ = m.targets(y)
    reader = m.codec.reader(h, seed, 128)
    a = reader.marginal(u)
    b = reader.shape(a, u)
    c = adjust(b, m.codec.basis.axes, m.chart.profile, m.profile_at(y), seed, 0.1, 1)[0]
    return u, a, b, c, describe(c, env["stats"]), m.coordinates(m.encode(c))


def assess(m, ref, key, x, y, seed):
    p, a, b, c, f, z = ref
    q, d, e, h, g, w = trace(m, y, seed)
    n = len(m.genes)
    v = q[:n] - p[:n]
    var = (q[2 * n : 3 * n] - q[:n] ** 2) - (p[2 * n : 3 * n] - p[:n] ** 2)
    zero = q[n : 2 * n] - p[n : 2 * n]
    norms = np.linalg.norm(x - y)
    stats = score(g, f)
    values = np.r_[
        norms,
        norms / np.linalg.norm(x),
        np.linalg.norm(v),
        abs(var).mean(),
        abs(zero).mean(),
        (a != d).mean(),
        (b != e).mean(),
        (c != h).mean(),
        abs(c.astype(float) - h).mean(),
        stats[:6],
        np.sqrt(np.mean((g["detected"] - f["detected"]) ** 2)),
        np.linalg.norm(f["local"] - g["local"]),
        np.linalg.norm(z - w),
    ]
    assert len(values) == len(labels)
    if key == "repeat":
        np.testing.assert_allclose(values, 0, atol=1e-12)
    return values


def one(i):
    m = env["model"]
    z = m.coordinates(m.encode(env["control"][source_rows(i, 17, 0)]))
    ctx = tuple(v[i] for v in env["context"])
    y = m.transport(z, ctx)
    ref = trace(m, y, draw_seed(i, 17, 0))
    assert digest(ref[3]) == env["hash"][i]
    cases = list(options(m, i, ctx, z, y))
    return i, (
        [k for k, u, s in cases],
        np.stack([assess(m, ref, k, y, u, s) for k, u, s in cases]),
    )


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    bg, _, idx, _, genes = partition(panel, "validation")
    m = load("top16", original / panel)
    b = m.field.codec.model.codec
    ctrl = np.load(root / panel / "training.npz")["controls"]
    scale = bank(b, b.take(ctrl), m.field.scale)["abundance_0.05_0.01_0.4"]
    f = np.load(original / panel / "evaluation.npz")
    np.testing.assert_array_equal(genes[idx], f["names"])
    env.update(
        model=m,
        context=m.prepare(genes[idx]),
        control=bg,
        stats=dict(np.load(root / panel / "statistics.npz")),
        scale=scale,
        hash=f["hashes"][:, 0, 0, list(f["arms"]).index("top16")],
    )
    with get_context("fork").Pool(workers) as pool:
        table = dict(jobs(pool, one, list(range(len(idx)))))
    arms = table[0][0]
    assert all(t[0] == arms for t in table.values())
    v = np.stack([table[i][1] for i in range(len(idx))])
    assert np.isfinite(v).all()
    np.savez(d / "stability.npz", arms=arms, metrics=labels, values=v, names=genes[idx])
    print(panel, arms, v.mean(0)[:, [1, 5, 7, 9, 11, 17]])
    env.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", 3)))
