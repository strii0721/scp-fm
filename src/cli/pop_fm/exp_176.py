"""Integer parity pairs; isolate local information, including at decoding."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import load, root
from src.cli.pop_fm.exp_161 import out as profiles
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_173 import out as short
from src.cli.scp_fm.panel_eval import jobs
from src.cli.scp_fm.screens import partition
from src.evaluation.pop_fm.parity import directions, make_pair, pairs, values
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.composition import ProfileFlow

out = root.parent / "exp_176"
arms = ["psi", "comp5158", "waves5158", "w3398"]
kinds = ["first", "middle", "late", "orthogonal"]
counts = [128, 512]
memo = {}


def source(b, bg, task):
    seed, key, size = task
    ids = np.random.default_rng([17603, seed]).choice(len(bg), 32, replace=False)
    x = bg[ids]
    w = directions(b.basis.axes, key, seed)
    cols = pairs(b.avg, w, seed, size)
    a = make_pair(x, cols)
    return a, w


def features(y):
    return expression(pad(y)).astype(float)


def trial(task):
    b = memo["models"]["psi"].field.codec.model.codec
    seed, key, size = task
    cells, w = source(b, memo["bg"], task)
    a, c = cells
    np.testing.assert_array_equal(a.sum(1), c.sum(1))
    np.testing.assert_array_equal(np.sort(a, axis=0), np.sort(c, axis=0))
    if seed == 0:
        np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(c, axis=1))
    t = np.stack([features(h) @ w for h in cells])
    mean = t[0].mean(0)
    sd = t[0].std(0)
    np.testing.assert_allclose(mean, t[1].mean(0), atol=1e-8)
    np.testing.assert_allclose(np.cov(t[0].T), np.cov(t[1].T), atol=1e-8)
    real = values(t, mean, sd)
    draw = 17609 + seed
    rows = []
    for name, m in memo["models"].items():
        z = np.stack([m.encode(v) for v in cells])
        orig = m.coordinates(z)
        end = m.chart.main + 32
        stop = m.chart.core.width if isinstance(m, ProfileFlow) else m.width
        low = abs(z[1, :end] - z[0, :end]).max()
        other = np.linalg.norm(z[1, stop:] - z[0, stop:])
        local = np.linalg.norm(z[1, end:stop] - z[0, end:stop])
        if name == "waves5158" and other > 1e-4:
            raise ArithmeticError("Symmetric statistics changed")
        z[1, :end] = z[0, :end]
        z[1, stop:] = z[0, stop:]
        v = m.coordinates(z)
        opts = {"strength": 0.1} if isinstance(m, ProfileFlow) else {}
        x, y = [m.decode(item, draw, **opts) for item in v]
        if seed == 0 and key == "first" and size == counts[0]:
            np.testing.assert_array_equal(x, m.decode(v[0], draw, **opts))
        p = values(np.stack([features(item) @ w for item in [x, y]]), mean, sd)
        rows.append(
            np.r_[
                low,
                other,
                local,
                np.linalg.norm(orig[0] - orig[1]),
                np.linalg.norm(v[0] - v[1]),
                np.mean(x != y),
                real[0] - real[1],
                p[0] - p[1],
                real.ravel(),
                p.ravel(),
            ]
        )
    return task, np.stack(rows)


def evaluate(panel, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    bg = partition(panel, "train")[0]
    models = {k: load(k, profiles / panel) for k in arms[:-1]}
    models[arms[-1]] = ProfileFlow.load(short / panel / arms[-1])
    memo.update(models=models, bg=bg)
    tasks = [(i, k, n) for i in range(16) for k in kinds for n in counts]
    with get_context("fork").Pool(workers) as pool:
        rows = dict(jobs(pool, trial, tasks))
    v = np.stack([rows[t] for t in tasks]).reshape(
        16, len(kinds), len(counts), len(arms), -1
    )
    assert np.isfinite(v).all()
    np.savez(d / "parity.npz", values=v, kinds=kinds, counts=counts, arms=arms)
    for i, k in enumerate(kinds):
        for j, n in enumerate(counts):
            x = v[:, i, j].mean(0)
            print(panel, k, n, x[:, [0, 1, 4, 5, 7, 9]].round(6))
    memo.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        evaluate(panel, int(os.getenv("WORKERS", 8)))
