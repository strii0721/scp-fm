"""Repeat-aware retrieval and independent squared conditional signal estimates."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import seeds
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_147 import out as draws
from src.cli.scp_fm.panel_eval import jobs
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.psi import AllocatedFlow

out = draws.parent / "exp_151"
keys = [
    "raw",
    "velocity",
    "full_mean",
    "location",
    "covariance",
    "depth",
    "local",
    "shape",
]
memo = {}


def pair_info(model, x):
    z = model.encode(x)
    u = model.coordinates(z)
    c = model.chart
    j = c.j
    h = c.main
    return [
        z,
        u,
        expression(pad(x)).mean(0, dtype=float),
        u[: j + 1],
        u[j + 1 : h],
        np.r_[u[j : j + 2], u[h : h + 32]],
        u[h + 32 :],
        u[j + 1 :],
    ]


def encode(job):
    i, seed, r = job
    ids = np.random.default_rng([12601, i, 128, seed, r]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    x = memo["cells"][ids + memo["edges"][i]]
    out = []
    for m in [False, True]:
        if m:
            x = x.copy()
            x[:, :, memo["mask"]] = 0
        assert np.all(x.sum(-1) > 0)
        out.append([pair_info(memo["model"], v) for v in x])
    return job, out


def test(x):
    # A shared permutation maps query condition i to gallery condition pi(i)
    # on every round, and its inverse is used in the other direction.
    n = x.shape[-1]
    a = np.zeros((n, n), dtype=np.int32)
    i = np.arange(n)
    assert x.shape[-2] == n
    for v in x:
        a[i, v.argmin(1)] += 1
        a[v.argmin(0), i] += 1
    rng = np.random.default_rng(15102)
    null = []
    for k in range(50):
        j = rng.permuted(np.broadcast_to(i, (999 if k == 0 else 1000, n)), axis=1)
        null.append(a[i, j].sum(1))
    ref = np.concatenate(null)
    score = a.trace()
    return [
        score / (2 * n * len(x)),
        (1 + np.sum(ref >= score)) / (len(ref) + 1),
        np.mean(ref) / (2 * n * len(x)),
    ]


def holm(p):
    p = np.asarray(p)
    i = np.argsort(p.ravel())
    q = np.empty(p.size)
    q[i] = np.minimum(
        1, np.maximum.accumulate(p.ravel()[i] * (p.size - np.arange(p.size)))
    )
    return q.reshape(p.shape)


def retrieve(panel, m, workers):
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    memo.clear()
    memo.update(
        cells=x, sizes=sizes, edges=np.r_[0, np.cumsum(sizes)], mask=idx, model=m
    )
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in valid]
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, encode, tasks))

    def distances(masked, j):
        v = np.array([[data[t][masked][a][j] for a in [0, 1]] for t in tasks]).reshape(
            6, len(valid), 2, -1
        )
        return np.stack([cdist(b[:, 0], b[:, 1]) for b in v])

    d = np.array([[distances(u, j) for j in range(len(keys))] for u in range(2)])
    i = np.arange(len(valid))
    hits = np.stack([d.argmin(-1) == i, d.argmin(-2) == i], axis=-2)
    a = np.load(previous / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], a["names"])
    np.testing.assert_array_equal(hits[0, :2], a["hits"][list(a["arms"]).index("psi")])
    s = np.array([[test(mat) for mat in group] for group in d])
    np.savez(
        out / panel / "retrieval.npz",
        names=genes[idx[valid]],
        mask=idx,
        keys=keys,
        distances=d,
        hits=hits,
        scores=s,
    )
    print("retrieval", panel, s[:, :2, :])
    return s[:, :2, 1]


def signal(panel, m):
    a = np.load(draws / panel / "validation.npz")
    z = a["targets"].astype(float) - m.field.mean
    h, d = m.prepare(a["names"])
    j = m.chart.j + 1
    main = m.chart.main
    subsets = [
        np.arange(j),
        np.arange(j, main),
        np.arange(main, main + 32),
        np.arange(main + 32, m.width),
        np.arange(j, m.width),
        np.arange(m.width),
    ]

    def norm(x):
        return np.square(x).sum(-1)

    def metrics(ix):
        x = z[..., ix]
        width = x.var(1, ddof=1).sum(-1)
        y = x.mean(1)
        total = norm(y) - width / x.shape[1]
        direct = norm(y) - norm(y - d[:, ix])
        indirect = norm(y - d[:, ix]) - norm(y - d[:, ix] - h[:, ix])
        return np.stack(
            [width, total, direct, indirect, norm(h[:, ix]), total - direct - indirect],
            axis=1,
        )

    r = np.stack([metrics(ix) for ix in subsets], axis=1)
    print("signal", panel, r.mean(0).round(5))
    np.savez(
        out / panel / "signal.npz",
        names=a["names"],
        values=r,
        metrics=[
            "variance",
            "signal",
            "direct",
            "indirect",
            "indirect_power",
            "unexplained",
        ],
        keys=["location", "covariance", "depth_hist", "local", "shape", "all"],
    )


if __name__ == "__main__":
    results = []
    for panel in ["H1", *panels]:
        (out / panel).mkdir(exist_ok=True, parents=True)
        m = AllocatedFlow.load(previous / panel / "psi")
        results.append(retrieve(panel, m, int(os.getenv("WORKERS", "3"))))
        signal(panel, m)
    adjusted = holm(np.asarray(results))
    print("Holm", adjusted.tolist())
    (out / "holm.json").write_text(
        json.dumps(dict(zip(["H1", *panels], adjusted.tolist(), strict=True)), indent=2)
    )
