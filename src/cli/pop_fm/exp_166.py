"""Separate endpoint compression and integer realization, using held-out observed samples."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import load, root
from src.cli.pop_fm.exp_161 import out as base
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.panel_eval import aux, describe, draw_seed, jobs
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.local.readout import standard
from src.nn.pop_fm.beta.cross_moments import exchange
from src.nn.pop_fm.beta.full_panel import conserve, match_moves, pad
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.scp_fm.chi import feasible
from src.nn.scp_fm.fit_local import aggregate

out = root.parent / "exp_166"
arms = ["initial", "four", "light", "mean", "marginal", "joint", "both", "cells"]
memo = {}


def align(b, marginal, source):
    """Keep the requested covariance while using a different gene mean."""
    _, cov = b.moments(source)
    means = (marginal[: len(b.center)] - b.center) @ b.axes
    u = np.r_[means, source[b.width - 2] - b.log_depth]
    cross = cov + np.outer(u, u)
    v = np.r_[
        marginal[: b.width - 2],
        source[b.width - 2 : b.width],
        cross[np.triu_indices(len(u))][:-1],
    ]
    np.testing.assert_allclose(b.moments(v)[1], cov, atol=1.0e-6)
    return v


def errors(a, b, basis):
    g = len(basis.center)
    x, y, z = np.split(a[: 3 * g], 3)
    u, v, w = np.split(b[: 3 * g], 3)
    q, r = basis.moments(a)
    t, s = basis.moments(b)
    return [
        np.linalg.norm(x - u),
        np.mean(abs((z - x * x) - (w - u * u))),
        np.mean(abs(y - v)),
        np.linalg.norm(q - t),
        np.linalg.norm(r - s) / np.linalg.norm(s).clip(1.0e-8),
    ]


def decoded(m, a, seed, check=False):
    b = m.field.codec.model.codec.basis
    true, h0 = aggregate(a, b, m.stats)
    true = true.astype(float)
    u = m.encode(a)
    z = m.coordinates(u)
    full, h = m.lift(z)
    reader = m.codec.reader(h, seed, 128)
    init = reader.marginal(full)
    four = reader.shape(init, full)
    if check:
        np.testing.assert_array_equal(four, m.decode(z, seed, strength=0.0))
    g = len(b.center)
    r = m.field.codec.model.codec.ref.marginal
    replace = r.expand(np.r_[true[:g], full[g * 3 :]]).astype(float)
    only_mean = align(b, replace, full)
    marg = align(b, true, full)
    joint = align(b, full, true)
    light = adjust(four, b.axes, m.chart.profile, m.profile_at(z), seed, 0.1)[0]
    yield init, full
    yield four, full
    yield light, full
    result = None
    for t, shape in [(only_mean, h), (marg, h), (joint, h0), (true, h0)]:
        center, cov = standard(m.stats, b, t)
        f = m.codec.reader(feasible(shape, center, cov), seed, 128)
        result = f.marginal(t)
        yield f.shape(result, t), t
    # Privileged diagnostic. Only the 48 scores and library sizes are given
    # to the placement solver, matched by depth, never used in prediction.
    depth = a.sum(1)
    goal = np.empty_like(a, dtype=np.int32)
    order = np.argsort(result.sum(1), kind="stable")
    goal[order] = a[np.argsort(depth, kind="stable")]
    y = conserve(result, goal.sum(1))
    e = b.projected(pad(y)) - b.projected(pad(goal))
    values, trace = exchange(
        pad(y), b.axes, e, seed, 4, True, balance=match_moves, block=256
    )
    assert np.all(np.diff(trace) <= 1.0e-7)
    np.testing.assert_array_equal(values.sum(1), goal.sum(1))
    yield values[:, :-1], true


def job(task):
    i, seed = task
    ids = np.random.default_rng([12601, i, 128, seed, 0]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    a, b = memo["cells"][memo["edges"][i] + ids]
    m = memo["m"]
    basis = m.field.codec.model.codec.basis
    stats = memo["stats"]
    ref = [describe(u, stats) for u in [a, b]]
    true = aggregate(a, basis, m.stats)[0].astype(float)
    z = m.coordinates(m.encode(a))
    scores = []
    diagnostic = []
    for y, goal in decoded(m, a, draw_seed(i, seed, 0), i == memo["first"]):
        assert y.dtype.kind in "iu" and y.min() >= 0 and y.sum(1).min() > 0
        pred = describe(y, stats)
        v, h = aggregate(y, basis, m.stats)
        v = v.astype(float)
        g = m.field.codec.model.codec
        projection = m.chart.core.projection
        main = m.chart.cross.take(g.take(v))
        comp = m.chart.profile.encode(
            np.log1p(y * (1.0e4 / y.sum(1, dtype=float))[:, None]).astype("f")
        )
        code = np.r_[main, projection.take(h), comp].astype("f")
        if i == memo["first"]:
            np.testing.assert_allclose(code, m.encode(y), atol=5.0e-5)
        reread = m.coordinates(code)
        d = (reread.astype(float) - z) ** 2
        diagnostic.append(
            np.r_[
                errors(goal, true, basis),
                errors(v, goal, basis),
                [np.sqrt(d[s].sum()) for s in m.chart.sections],
                np.sqrt(d.sum()),
            ]
        )
        scores.append([np.r_[score(pred, w), aux(pred, w)] for w in ref])
    return task, np.stack(scores), np.stack(diagnostic)


def trial(panel, workers):
    path = out / panel
    path.mkdir(parents=True, exist_ok=True)
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    m = load("comp5158", base / panel)
    memo.update(
        m=m,
        stats=dict(np.load(root / panel / "statistics.npz")),
        cells=x,
        edges=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
        first=valid[0],
    )
    tasks = [(i, seed) for seed in seeds for i in valid]
    print(panel, len(tasks), flush=True)
    with get_context("fork").Pool(workers) as pool:
        table = {t: (s, d) for t, s, d in jobs(pool, job, tasks)}
    v, w = [
        np.stack([table[t][j] for t in tasks]).reshape(
            len(seeds), len(valid), len(arms), *table[tasks[0]][j].shape[1:]
        )
        for j in range(2)
    ]
    assert np.isfinite(v).all() and np.isfinite(w).all()
    np.savez(
        path / "readout.npz",
        values=v,
        errors=w,
        arms=arms,
        names=genes[idx[valid]],
        seeds=seeds,
    )
    for k, a, b in zip(arms, v.mean((0, 1)), w.mean((0, 1)), strict=True):
        print(
            panel, k, a[:, [1, 2, 3, 4, 12]].ravel().round(5), b[[0, 5, 9, -1]].round(5)
        )
    memo.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        trial(panel, int(os.getenv("WORKERS", 6)))
