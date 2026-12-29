"""Train a positive coordinate scale and check out-of-fold distance rankings."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.stats import rankdata

from src.cli.pop_fm.exp_161 import load, panels, root
from src.cli.pop_fm.exp_161 import out as profiles
from src.cli.scp_fm.panel_eval import jobs
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.metric import bank

out = root.parent / "exp_189"
memo = {}


def blocks(a, b):
    v = a @ b.T
    return np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1) - 2 * v


def code(x):
    m = memo["model"]
    f = memo["stats"]
    a = expression(pad(x))
    mean = a.mean(0, dtype=float)
    q = (a - f["mean"]) @ f["components"].T
    y = np.sort((q - q.mean(0)) @ f["directions"], axis=0).ravel()
    return mean, y, m.coordinates(m.encode(x))


def normalize(a):
    r = rankdata(a, axis=-1)
    u = r - r.mean(-1, keepdims=True)
    return u / np.linalg.norm(u, axis=-1, keepdims=True).clip(1e-12)


def assess(a, b, refs):
    d = blocks(a, b)
    m = np.diag(d)
    ranks = 1 + np.concatenate([(d < m[:, None]).sum(1), (d < m[None, :]).sum(0)])

    def corr(x, t):
        i = np.triu_indices(len(x), 1)
        return normalize(blocks(x, x)[i]) @ t

    geo = (corr(a, refs[1]) + corr(b, refs[0])) * 0.5
    return np.r_[(ranks == 1).mean(), (1.0 / ranks).mean(), geo, m.mean(), d.mean()]


def trial(seed):
    rows = []
    for i in memo["valid"]:
        ids = np.random.default_rng([18904, seed, i]).choice(
            memo["sizes"][i], (2, 128), replace=False
        )
        a, b = memo["x"][memo["edges"][i] + ids]
        rows.append((code(a), code(b)))
    pairs = [
        [np.stack([v[side][item] for v in rows]) for item in range(3)]
        for side in range(2)
    ]
    u, v = [p[-1].astype(float) for p in pairs]
    model = memo["model"]
    c = model.chart
    ix = np.split(
        np.arange(model.width),
        [
            model.field.codec.model.codec.extra.shape[1],
            c.start,
            c.j,
            c.j + 2,
            c.main,
            c.core.width,
        ],
    )
    noise = np.array([((u[:, k] - v[:, k]) ** 2).sum(1).mean() / 2 for k in ix])
    # Repeat each search on the same held-out fold of conditions.
    folds = np.array_split(np.random.default_rng(18913).permutation(len(rows)), 3)
    data = []
    for q in folds:
        iu = np.triu_indices(len(q), 1)
        refs = [
            normalize(np.stack([blocks(y[q], y[q])[iu] for y in p[:2]])).T
            for p in pairs
        ]
        results = []
        for scale in memo["bank"].values():
            a = u[q] * scale
            b = v[q] * scale
            t = assess(a, b, refs)
            err = np.abs(a.astype("f") / scale - u[q]).max()
            results.append(np.r_[t, err])
        data.append(results)
    return seed, (np.asarray(data), noise)


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    m = load("comp5158", profiles / panel)
    _, x, idx, sizes, genes = partition(panel, "train", True)
    valid = np.flatnonzero(sizes >= 256)
    b = m.field.codec.model.codec
    ctrl = np.load(root / panel / "training.npz")["controls"]
    scales = bank(b, b.take(ctrl), m.field.scale)
    memo.update(
        model=m,
        x=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        valid=valid,
        bank=scales,
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    with get_context("fork").Pool(workers) as pool:
        rows = dict(jobs(pool, trial, list(range(8))))
    memo.clear()
    v, n = [np.stack(y) for y in zip(*[rows[i] for i in range(8)], strict=True)]
    scores = v.mean((0, 1))
    ratio = np.array([z.max() / z.min() for z in scales.values()])
    assert (
        np.isfinite(v).all()
        and np.isfinite(ratio).all()
        and abs(v[..., -1]).max() < 1.0e-5
    )
    np.savez(
        d / "train.npz",
        values=v,
        noise=n,
        arms=list(scales),
        scales=np.stack(list(scales.values())),
        names=genes[idx[valid]],
        ratio=ratio,
    )
    print(panel, len(valid), scores[0].round(6), scores[:, 0].max())
    return list(scales), scores


def choose(arms, t):
    delta = t - t[:, :1]
    ok = (delta[:, :, 2:4].mean(2) >= -0.03).all(0) & (delta[:, :, 0] >= -0.03).all(0)
    gain = delta[:, :, :2].mean((0, 2))
    best = arms[np.argmax(np.where(ok, gain, -np.inf))]
    return dict(arms=arms, allowed=ok.tolist(), gain=gain.tolist(), chosen=best)


if __name__ == "__main__":
    a, b = zip(
        *[run(panel, int(os.getenv("WORKERS", 6))) for panel in ["H1", *panels]],
        strict=True,
    )
    assert a[0] == a[1] == a[2]
    v = choose(a[0], np.stack(b))
    (out / "decision.json").write_text(json.dumps(v, indent=2))
    print(v["chosen"])
