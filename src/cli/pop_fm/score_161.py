"""Matched readout and recall with profile coordinates included in the field."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import keys, load, out, previous, root
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.panel_eval import aux, describe, draw_seed, jobs
from src.cli.scp_fm.score_139 import recall
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.composition import Composition

info = {}


def job(task):
    i, seed, r = task
    ids = np.random.default_rng([12601, i, 128, seed, r]).choice(
        info["sizes"][i], (2, 128), replace=False
    )
    x = info["cells"][info["edges"][i] + ids]
    op = info["op"]

    def points(y):
        return np.sort(op.values(expression(pad(y))), axis=0)

    target = np.stack([points(a) for a in x])
    real = [describe(a, info["stats"]) for a in x]
    scores = []
    shape = []
    features = []
    for m in info["models"].values():
        z = np.stack([m.encode(a) for a in x])
        u, v = [m.coordinates(w) for w in z]
        features.append((z, np.stack([u, v])))
        pred = m.decode(u, draw_seed(i, seed, r))
        y = describe(pred, info["stats"])
        scores.append([np.r_[score(y, a), aux(y, a)] for a in real])
        shape.append(np.sqrt((((points(pred) - target) / op.scale) ** 2).mean(1)))
    return task, np.stack(scores), np.stack(shape), features


def run(panel, workers):
    path = out / panel
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    models = {k: load(k, path) for k in keys}
    p = models["comp5158"].chart.profile
    q = models["waves5158"].chart.profile
    op = Composition(
        p.center,
        np.r_[p.offset, q.offset[2:]],
        np.r_[p.scale, q.scale[2:]],
        tuple(range(6)),
    )
    valid = np.flatnonzero(sizes >= 256)
    stats = dict(np.load(root / panel / "statistics.npz"))
    info.update(
        cells=x,
        op=op,
        edges=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
        models=models,
        stats=stats,
    )
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in valid]
    print(panel, len(tasks), len(keys), flush=True)
    results = {}
    with get_context("fork").Pool(workers) as pool:
        for t, *v in jobs(pool, job, tasks):
            results[t] = v
    values = np.stack([results[t][0] for t in tasks]).reshape(
        6, len(valid), len(keys), 2, -1
    )
    shape = np.stack([results[t][1] for t in tasks]).reshape(
        6, len(valid), len(keys), 2, -1
    )
    hits = np.stack(
        [
            [recall(np.stack([results[t][2][j][i] for t in tasks])) for i in range(2)]
            for j in range(len(keys))
        ]
    )
    ref = np.load(previous / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], ref["names"])
    j = list(ref["arms"]).index("psi")
    np.testing.assert_allclose(values[:, :, 0], ref["values"][:, :, j], atol=1.0e-7)
    np.testing.assert_array_equal(hits[0], ref["hits"][j])
    np.savez(
        path / "readout.npz",
        values=values,
        shape=shape,
        hits=hits,
        metrics=ref["metrics"],
        arms=keys,
        names=ref["names"],
    )
    for key, v, e, h in zip(
        keys, values.mean((0, 1)), shape.mean((0, 1)), hits.mean((2, 3, 4)), strict=True
    ):
        print(key, v[:, [1, 2, 13]].ravel().round(5), e[0].round(3), h.round(4))
    info.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", 5)))
