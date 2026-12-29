"""Factorial shape sensitivity on the additive population code."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import seeds
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.panel_eval import jobs
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.local import centered
from src.nn.pop_fm.beta.compact import Graph, LocalProjection
from src.nn.pop_fm.beta.completion import covariance
from src.nn.scp_fm.omega import OmegaFlow, training_moments
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_152"
qs = [0, 1, 2, 4, 8]
rs = [0, 16, 32, 64, 128, 224]
layouts = sorted(set([(q, 32) for q in qs] + [(4, r) for r in rs] + [(0, 0), (8, 224)]))
memo = {}


def label(q, r):
    return f"g{q}_l{r}"


def diagnose(task):
    i, seed, r = task
    m = memo["psi"]
    b = m.field.codec.model.codec
    ids = np.random.default_rng([12601, i, 128, seed, r]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    x = memo["x"][memo["edges"][i] + ids[0]]
    z = b.encode(x)
    q = z[b.n_mean : b.depth_index]
    s = covariance(z.astype(float), q.astype(float), b.depth_index, b.basis.log_depth)
    p = m.stats.project(x, b.basis)
    mu, s8 = centered(p)
    u = m.stats.vector(p, "mixed")[32:]
    v = m.stats.reference_at(mu, s8, "mixed")[32:]
    residual = u - v
    cov = []
    i0 = np.r_[-1, np.arange(7)]
    for c in memo["graphs"]:
        y = c.approximate(s)
        t = y - s
        cov.append(
            [
                np.linalg.norm(t),
                np.linalg.norm(t) / np.linalg.norm(s).clip(1.0e-12),
                np.linalg.eigvalsh(y).min(),
                np.max(np.abs(t[np.ix_(i0, i0)])),
            ]
        )
    local = []
    for op in memo["projectors"]:
        a = op.axes
        j = residual - (residual @ a) @ a.T
        local.append(
            [
                np.linalg.norm(j),
                np.linalg.norm(j) / np.linalg.norm(residual).clip(1.0e-12),
            ]
        )
    return task, np.array(cov), np.array(local)


def fit(layout):
    q, r = layout
    p = memo["dest"] / label(q, r)
    m = OmegaFlow.fit_from(memo["psi"], memo["train"], q, r, cache=memo["info"])
    m.save(p)
    saved = OmegaFlow.load(p)
    x = memo["example"]
    z = m.encode(x)
    added = (m.encode(x[:37]) * 37.0 + m.encode(x[37:]) * 91.0) / 128
    u = m.coordinates(z)
    v = m.from_coordinates(u)
    w = saved.encode(x)
    np.testing.assert_array_equal(w, z)
    np.testing.assert_array_equal(saved.coordinates(w), u)
    y = saved.decode(u, 17)
    np.testing.assert_array_equal(y, m.decode(u, 17))
    assert z.shape == u.shape == (m.width,) and z.dtype == np.float32
    extra = dict(
        reversed=float(abs(z - m.encode(x[::-1])).max()),
        replicated=float(abs(z - m.encode(np.tile(x, (2, 1)))).max()),
        weighted=float(abs(z - added).max()),
        roundtrip=float(abs(v - z).max()),
    )
    assert max(extra.values()) < 2.0e-4
    rng = np.random.default_rng(15202)
    move = rng.normal(size=(24, len(z))) / np.sqrt(len(z))
    probes = u + np.geomspace(0.03, 4, 24)[:, None] * move
    a = m.from_coordinates(probes)
    eig = np.linalg.eigvalsh(m.chart.cross.matrix(a[:, : m.chart.main]))
    assert eig.min() > -1.0e-6 and np.isfinite(a).all()
    xpred, _, ypred = m.predict(x, m.genes[-1])
    np.testing.assert_array_equal(saved.decode(ypred), xpred)
    return label(q, r), dict(
        width=m.width, bytes=z.nbytes, smallest=float(eig.min()), **extra
    )


def run(panel, workers):
    tic = time.monotonic()
    m = AllocatedFlow.load(previous / panel / "psi")
    train = dict(np.load(root / panel / "training.npz"))
    cache = training_moments(m, train)
    dest = out / panel
    dest.mkdir(parents=True, exist_ok=True)
    bg, _, _, _, _ = partition(panel, "train")
    graphs = [Graph.learn(cache[0], m.chart.cross.ld, q) for q in qs]
    projections = [LocalProjection.fit(cache[1], r) for r in rs]
    memo.clear()
    memo.update(
        psi=m,
        train=train,
        dest=dest,
        info=cache,
        example=bg[:128],
        graphs=graphs,
        projectors=projections,
    )
    with get_context("fork").Pool(min(workers, 3)) as pool:
        records = {}
        for k, t in pool.imap_unordered(fit, layouts):
            print(panel, k, t)
            records[k] = t
    (dest / "audit.json").write_text(json.dumps(records, sort_keys=True, indent=2))
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    memo.update(x=x, edges=np.r_[0, np.cumsum(sizes)], sizes=sizes)
    valid = np.flatnonzero(sizes >= 256)
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in valid]
    with get_context("fork").Pool(workers) as pool:
        values = {t: (c, l) for t, c, l in jobs(pool, diagnose, tasks)}
    cov, local = [
        np.stack(v).reshape(6, len(valid), *v[0].shape)
        for v in zip(*(values[t] for t in tasks), strict=True)
    ]
    np.savez(
        dest / "moments.npz",
        names=genes[idx[valid]],
        cov=cov,
        local=local,
        qs=qs,
        rs=rs,
    )
    print(
        "moments",
        panel,
        cov.mean((0, 1))[:, 1],
        local.mean((0, 1))[:, 1],
        round(time.monotonic() - tic, 1),
    )
    memo.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", "6")))
