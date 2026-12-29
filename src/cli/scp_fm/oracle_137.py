"""Retrieve disjoint populations and decode observed codes, separated from prediction."""

import os
import sys
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm import h1, kolf
from src.cli.pop_fm.score_096 import metrics, score, seeds
from src.cli.scp_fm.exp_137 import out
from src.cli.scp_fm.panel_eval import aux, describe, draw_seed, jobs
from src.cli.scp_fm.screens import higher, partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.chi import LocalFlow

memo = {}
arms = ["empirical", "chi", "no_local", "mean_only", "source"]
representations = [
    "full_mean",
    "additive",
    "velocity",
    "lowrank",
    "shape",
    "local",
    "depth",
    "no_target_mean",
]


def pair(i, seed, r, n):
    edges = memo["edges"]
    rng = np.random.default_rng([12601, i, n, seed, r])
    ix = edges[i] + rng.choice(edges[i + 1] - edges[i], (2, n), replace=False)
    assert len(set(ix.ravel())) == 2 * n
    return memo["cells"][ix]


def one(task):
    i, seed, r, n = task
    m = memo["model"]
    s = memo["stats"]
    a, b = pair(i, seed, r, n)
    ra, rb = [m.encode(x) for x in [a, b]]
    z, w = [m.coordinates(x) for x in [ra, rb]]
    means = [expression(pad(x)).mean(0, dtype=float).astype("f") for x in [a, b]]
    vals = np.stack(means)
    masked = vals.copy()
    masked[:, memo["idx"]] = 0
    state = np.stack([z, w])
    features = [
        vals,
        np.stack([ra, rb]),
        state,
        state @ m.field.basis,
        state[:, m.chart.j + 1 :],
        state[:, -224:],
        state[:, m.chart.j : m.chart.j + 1],
        masked,
    ]
    diag = np.array(
        [
            np.max(abs(ra - m.from_coordinates(z))),
            np.max(abs(ra - m.encode(a[::-1]))),
            np.max(abs(ra - m.encode(np.vstack([a, a])))),
        ]
    )
    info = None
    if n == 128 and memo["decode"]:
        left, right = [describe(x, s) for x in (a, b)]
        draw = draw_seed(i, seed, r)
        rng = np.random.default_rng([13710, i, seed, r])

        def compare(y):
            return [np.r_[score(y, t), aux(y, t)] for t in (left, right)]

        xs = []
        for name in arms:
            v = z.copy()
            if name == "source":
                xs.append(compare(left))
                continue
            if name == "empirical":
                decoded = a[rng.integers(n, size=n)]
            else:
                if name == "no_local":
                    v[-224:] = -(m.field.center[-224:] * m.field.scale[-224:])
                elif name == "mean_only":
                    # Keep mean and mean log-depth. Use NTC shape in velocity coordinates.
                    v[m.chart.j + 1 :] = 0
                decoded = m.decode(v, draw)
            xs.append(compare(describe(decoded, s)))
        info = np.stack(xs)
    return task, features, diag, info


def retrieve(a):
    # a: random trial, target, two disjoint samples, coordinates
    out = []
    for trial in a:
        left, right = trial.transpose(1, 0, 2)
        d = cdist(left, right)
        ix = np.arange(len(d))
        out.append(np.stack([v.argmin(1) == ix for v in (d, d.T)]))
    return np.array(out)


def run(
    panel,
    root,
    dest,
    role,
    workers,
    original=False,
    decode=True,
    ns=(32, 128),
    model=None,
    stats=None,
):
    memo.clear()
    dest.mkdir(exist_ok=True, parents=True)
    _, cells, idx, sizes, genes = partition(panel, role, True)
    if original:
        model = LocalFlow.load(h1.out.parent / "exp_134/residual")
        if decode:
            stats = dict(np.load(h1.out / "statistics.npz"))
            bg = partition("H1", "train")[0]
            u = np.vstack(
                [
                    (expression(pad(bg[j : j + 512])) - stats["mean"])
                    @ stats["components"][:10].T
                    for j in range(0, len(bg), 512)
                ]
            )
            stats = higher(stats, u)
    elif model is None:
        model = LocalFlow.load(root / "model")
        stats = dict(np.load(root / "statistics.npz"))
    np.testing.assert_array_equal(model.genes, genes)
    memo.update(
        model=model,
        stats=stats,
        cells=cells,
        idx=idx,
        edges=np.r_[0, np.cumsum(sizes, dtype=np.int64)],
        decode=decode,
    )
    print("oracle", panel, len(idx), model.width, flush=True)
    for n in ns:
        valid = np.flatnonzero(sizes >= 2 * n)
        assert len(valid) >= 2
        tasks = [(i, seed, r, n) for seed in seeds for r in range(2) for i in valid]
        entries = {}
        with get_context("fork").Pool(workers) as pool:
            for t, v, d, o in jobs(pool, one, tasks):
                entries[t] = v, d, o
        result = [entries[t] for t in tasks]
        hits = np.stack(
            [
                retrieve(
                    np.stack([a[0][j] for a in result]).reshape(6, len(valid), 2, -1)
                )
                for j in range(len(representations))
            ]
        )
        diag = np.stack([a[1] for a in result])
        print(
            "recall",
            n,
            len(valid),
            dict(zip(representations, hits.mean((1, 2, 3)).round(5))),
            diag.max(0),
            flush=True,
        )
        np.savez(
            dest / f"recall_{n}.npz",
            reps=representations,
            hits=hits,
            diag=diag,
            names=genes[idx[valid]],
            sizes=sizes[valid],
            tasks=tasks,
        )
        if n == 128 and decode:
            values = np.stack([a[2] for a in result]).reshape(
                6, len(valid), len(arms), 2, -1
            )
            for name, x in zip(arms, values.mean((0, 1)), strict=True):
                print(name, x[:, [0, 1, 2, 4, 5, 8, 12]].round(5))
            np.savez(
                dest / "readout.npz",
                names=genes[idx[valid]],
                sizes=sizes[valid],
                arms=arms,
                values=values,
                metrics=metrics
                + ["local_gram", "complexity_w2", "norm_sw2", "normalized_tail"],
            )


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", "8"))
    for panel in sys.argv[1:] or ["original", *kolf.panels, "H1"]:
        root = out / panel
        if panel == "original":
            run("H1", root, root, "validation", workers, True, False)
        else:
            run(panel, root, root, "validation", workers)
