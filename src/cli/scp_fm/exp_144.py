"""A support/query intervention. Which population change can the flow carry?"""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import metrics, seeds
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.panel_eval import describe, draw_seed, jobs, pair, shuffled
from src.cli.scp_fm.screens import partition
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_144"
arms = [
    "unseen",
    "location",
    "shape",
    "all",
    "second",
    "shape_shuffle",
    "shrink",
    "shrink_location",
]
memo = {}


def reliability(m, tr):
    b = m.field.codec.model
    raw = np.concatenate([b.cross.take(b.codec.take(tr["full"])), tr["high"]], axis=-1)
    z = m.coordinates(raw).astype(float)
    idx = b.train["idx"]
    from src.nn.scp_fm.phi import directions

    direct = (
        (tr["full"][np.arange(len(idx)), 0, idx] - b.baseline[idx])[:, None]
        * directions(m.field.codec, idx)
        * m.field.scale
    )
    # Trace reliability based only on non-direct between-intervention variability.
    bias = (z[:, 1:].mean(1) - z[:, 0]).mean(0)
    bias[: m.chart.j + 1] = 0
    w = z[:, 1:] - direct[:, None]
    within = w.var(1, ddof=1).mean(0)
    between = w.mean(1).var(0, ddof=1) - within / w.shape[1]
    ratio = np.empty(m.width)
    blocks = np.split(
        np.arange(m.width),
        [m.chart.start, m.chart.j, m.chart.j + 1, m.chart.main, m.chart.main + 32],
    )
    r = []
    for i in blocks:
        v = between[i].sum().clip(0) / within[i].sum().clip(1e-10)
        ratio[i] = v
        r.append(float(v))
    return bias, ratio, r


def split(i, seed):
    n = memo["sizes"][i]
    k = min(512, n - 256)
    assert k >= 128
    ids = np.random.default_rng([14400, i, seed]).choice(n, k + 256, replace=False)
    assert len(np.unique(ids)) == k + 256
    a = ids + memo["edges"][i]
    return a[:k], a[k:].reshape(2, 128)


def support(i, seed):
    p, _ = split(i, seed)
    m = memo["model"]
    v = m.coordinates(m.encode(memo["x"][p])).astype(float)
    return v + (1 - 128 / len(p)) * memo["bias"]


def shifts(i, seed):
    m = memo["model"]
    k = min(512, memo["sizes"][i] - 256)
    q = memo["shifts"][i]
    z = support(i, seed)
    d = z - q
    h = m.chart.j + 1
    f = m.chart.main
    a = np.zeros(m.width)
    a[:h] = 1
    b = np.zeros(m.width)
    b[:f] = 1
    u = memo["ratio"] / (memo["ratio"] + 128 / k)
    other = memo["swap"][i]
    w = support(other, seed) - memo["shifts"][other]
    v = np.stack(
        [
            q,
            q + a * d,
            q + (1 - a) * d,
            z,
            q + b * d,
            q + a * d + (1 - a) * w,
            q + u * d,
            q + a * u * d,
        ]
    )
    return v, k


def one(task):
    i, seed = task
    m = memo["model"]
    delta, k = shifts(i, seed)
    ys = []
    diagnostics = []
    for r in range(2):
        c = memo["bg"]
        x = c[
            np.random.default_rng([10013, i, seed, r]).choice(len(c), 128, replace=True)
        ]
        z = m.coordinates(m.encode(x))
        ctx = memo["ctx"]
        original = m.transport(z, (ctx[0][i], ctx[1][i]))
        noise = m.transport(z, (np.zeros(m.width), -m.field.mean)).astype(float)
        goals = noise + delta
        np.testing.assert_allclose(goals[0], original, atol=3e-7)
        draw = draw_seed(i, seed, r)
        ys.append(
            [describe(m.decode(y.astype("f"), draw), memo["stats"]) for y in goals]
        )
        diagnostics.append(goals)
    _, ref = split(i, seed)
    a, b = [describe(memo["x"][p], memo["stats"]) for p in ref]
    u = np.stack([pair(x, y, a, b) for x, y in zip(*ys, strict=True)])
    # State error, distinct from decoded population discrepancy.
    t = np.stack([m.coordinates(m.encode(memo["x"][p])) for p in ref])
    d = np.stack(diagnostics) - t[:, None]
    diag = np.stack(
        [(d[:, :, s] ** 2).sum(-1).mean(0) for s in m.chart.sections], axis=-1
    )
    return i, seed, k, u, diag


def run(panel, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    m = AllocatedFlow.load(previous / panel / "psi")
    tr = np.load(root / panel / "training.npz")
    bias, ratio, r = reliability(m, tr)
    bg, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 384)
    ctx = m.prepare(genes[idx])
    partner = valid[shuffled(len(valid))]
    memo.clear()
    memo.update(
        bias=bias,
        ratio=ratio,
        ctx=ctx,
        shifts=ctx[0] + ctx[1] + m.field.mean,
        model=m,
        x=x,
        bg=bg,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        stats=dict(np.load(root / panel / "statistics.npz")),
        swap=dict(zip(valid, partner, strict=True)),
    )
    tasks = [(i, seed) for seed in seeds for i in valid]
    records = {}
    print(panel, len(valid), r)
    with get_context("fork").Pool(workers) as pool:
        for i, s, n, a, v in jobs(pool, one, tasks):
            records[i, s] = n, a, v
    sizes, values, state = [
        np.stack(item) for item in zip(*(records[t] for t in tasks), strict=True)
    ]
    values = values.reshape(3, len(valid), len(arms), -1)
    state = state.reshape(3, len(valid), len(arms), -1)
    np.savez(
        d / "diagnostics.npz",
        arms=arms,
        names=genes[idx[valid]],
        sizes=sizes.reshape(3, -1),
        ratios=r,
        values=values,
        state=state,
        metrics=metrics
        + [
            "within",
            "real_within",
            "energy",
            "cen_energy",
            "cen_within",
            "cen_real",
            "local",
            "detected",
            "norm_sw2",
            "tail",
        ],
    )
    for name, v in zip(arms, values.mean((0, 1)), strict=True):
        print(name, v[[0, 1, 2, 5, 8, 9, 12, 13, 14, 15, 18]].round(6))
    (d / "audit.json").write_text(
        json.dumps(
            dict(
                valid=len(valid),
                seed=seeds,
                reference=sizes.reshape(3, -1)[0].tolist(),
                ratios=r,
                permutation=genes[idx[partner]].tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", "10")))
