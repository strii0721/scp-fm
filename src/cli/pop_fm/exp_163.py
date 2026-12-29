"""Paired population retrieval with disjoint technical groups or guide IDs."""

import json
import os
import sys
from multiprocessing import get_context

import h5py
import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm import h1, kolf
from src.cli.pop_fm.exp_161 import load
from src.cli.pop_fm.exp_161 import out as previous
from src.cli.scp_fm.screens import partition
from src.evaluation.pop_fm.encoder.metrics import nearest
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad

out = previous.parent / "exp_163"
keys = ["psi", "base5030", "comp5158", "waves5158"]
arms = ["technical", "pseudobulk"] + [k + "_" + s for k in keys for s in ["raw", "fm"]]
metrics = [
    "recall",
    "normalized_rank",
    "centered_recall",
    "centered_rank",
    "centered_dot",
    "centered_cos",
]
env = {}


def tags(panel, idx, sizes, genes):
    if panel == "H1":
        path = h1.path("validation")
        label, guide, block = "target_gene", "guide_id", "batch"
    else:
        path = kolf.filename(panel)
        label, guide, block = "gene_target_ensembl_id", "gRNA", "channel"
    with h5py.File(path) as f:
        o = f["obs"]
        obs = {k: h1.column(o[k]) for k in {label, guide, block, "batch"}}
    if panel == "H1":
        r = np.flatnonzero(obs[label] != h1.control)[
            np.concatenate(list(h1.groups("validation").values()))
        ]
        expected = genes[idx]
    else:
        t = np.load(kolf.out / panel / "validation.npz")
        r = t["rows"]
        expected = t["ens"]
        np.testing.assert_array_equal(obs[block][r], t["channels"])
    np.testing.assert_array_equal(obs[label][r], np.repeat(expected, sizes))
    assert len(set(r)) == len(r)
    return r, obs[block][r], obs[guide][r], obs["batch"][r]


def plan(panel, sizes, block, guide):
    edges = np.r_[0, np.cumsum(sizes)]
    levels, code = np.unique(block, return_inverse=True)
    for method in ["blocked", "guide"]:
        for rnd in range(6):
            rng = np.random.default_rng([16301, int(method == "guide"), rnd])
            split = np.zeros(len(block), bool)
            if method == "blocked":
                left = (
                    rng.permutation(len(levels))[: len(levels) // 2]
                    if panel == "H1"
                    else np.array([0, rnd % 3 + 1])
                )
                split[:] = np.isin(code, left)
                assert not set(block[split]) & set(block[~split])
            else:
                for j, n in enumerate(sizes):
                    s = slice(edges[j], edges[j + 1])
                    labels = rng.permutation(np.unique(guide[s]))
                    split[s] = np.isin(guide[s], labels[: len(labels) // 2])
                    assert not set(guide[s][split[s]]) & set(guide[s][~split[s]])
            for n in (64, 128):
                eligible = []
                ids = []
                for j in range(len(sizes)):
                    v = np.arange(edges[j], edges[j + 1])
                    a, b = v[split[v]], v[~split[v]]
                    if min(len(a), len(b)) < n:
                        continue
                    paired = np.stack([rng.choice(t, n, replace=False) for t in (a, b)])
                    ref = rng.choice(v, (2, n), replace=False)
                    assert len(np.unique(ref)) == len(np.unique(paired)) == 2 * n
                    eligible.append(j)
                    ids.append([paired, ref])
                yield (
                    method,
                    n,
                    rnd,
                    np.array(eligible, dtype=int),
                    np.array(ids, dtype=int),
                )


def rank(d):
    def score(v):
        x = v.diagonal()[:, None]
        other = ((v > x) + 0.5 * (v == x)).sum(1) - 0.5
        return other / (len(x) - 1)

    return 0.5 * (score(d) + score(d.T))


def compare(x):
    a, b = x[:, 0].astype(float), x[:, 1].astype(float)
    d = cdist(a, b)
    a -= a.mean(0)
    b -= b.mean(0)
    c = cdist(a, b)
    dot = (a * b).sum(1)
    scale = np.sqrt((a * a).sum() * (b * b).sum()) / len(a)
    return np.stack(
        [nearest(d), rank(d), nearest(c), rank(c), dot, dot / max(scale, 1.0e-12)],
        axis=-1,
    )


def encode(ix):
    x = env["cells"][ix]
    v = [
        np.bincount(env["batch"][ix], minlength=env["num"]) / len(ix),
        expression(pad(x)).mean(0, dtype=float),
    ]
    for m in env["models"]:
        z = m.encode(x)
        v.extend([z, m.coordinates(z)])
    return v


def evaluate(job):
    m, n, r, eligible, ids = job
    row = dict(kind=m, n=n, round=r, count=len(eligible), eligible=eligible.tolist())
    h = f"{m}_{n}_{r}.npz"
    d = env["path"] / h
    if len(eligible) < 3:
        np.savez(d, eligible=eligible, raw=env["rows"][ids], positions=ids)
        return row
    results = []
    for q in range(2):
        vectors = [encode(x) for pair in ids[:, q] for x in pair]
        results.append(
            np.stack(
                [
                    compare(np.stack(col).reshape(len(eligible), 2, -1))
                    for col in zip(*vectors, strict=True)
                ]
            )
        )
    values = np.stack(results)
    assert np.isfinite(values).all()
    np.savez(
        d,
        eligible=eligible,
        raw=env["rows"][ids],
        positions=ids,
        values=values,
        arms=arms,
        metrics=metrics,
        names=env["names"][eligible],
    )
    return row


def run(panel, workers):
    path = out / panel
    path.mkdir(exist_ok=True, parents=True)
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    rows, block, guide, batch = tags(panel, idx, sizes, genes)
    levels, codes = np.unique(block, return_inverse=True)
    models = [load(k, previous / panel) for k in keys]
    for m in models:
        np.testing.assert_array_equal(m.genes, genes)
    env.update(
        path=path,
        cells=x,
        models=models,
        batch=codes,
        rows=rows,
        num=len(levels),
        names=genes[idx],
    )
    todo = list(plan(panel, sizes, block, guide))
    stats = dict(
        conditions=len(sizes),
        rows=len(rows),
        batch=len(set(batch)),
        technical=len(levels),
        guides=len(set(guide)),
    )
    print(panel, stats, flush=True)
    np.savez(
        path / "identity.npz",
        positions=rows,
        technical=codes,
        guide=np.unique(guide, return_inverse=True)[1],
        batch=np.unique(batch, return_inverse=True)[1],
        sizes=sizes,
        names=genes[idx],
    )
    with get_context("fork").Pool(workers) as pool:
        records = []
        for rec in pool.imap_unordered(evaluate, todo):
            records.append(rec)
            print(panel, rec["kind"], rec["n"], rec["round"], rec["count"], flush=True)
    (path / "audit.json").write_text(
        json.dumps(dict(stats=stats, records=records), indent=2)
    )
    env.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *kolf.panels]:
        run(panel, int(os.getenv("WORKERS", "3")))
