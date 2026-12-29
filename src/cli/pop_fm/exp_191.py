"""Refit from scratch without the retrieval candidates, plus two matched-rank controls."""

import json
import os
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_189 import (
    assess,
    blocks,
    choose,
    expression,
    jobs,
    memo,
    normalize,
    pad,
    panels,
    partition,
    root,
)
from src.cli.scp_fm.screens import Selected
from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.pop_fm.beta.allocation.allocation import loss_table
from src.nn.pop_fm.beta.sparse.adaptive import response_axes
from src.nn.scp_fm.composition import ProfileFlow, profile_bank
from src.nn.scp_fm.fit_local import fit_local
from src.nn.scp_fm.fit_population import base_budget, measurements
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_191"
methods = ["held", "seen", "random"]


def trial(seed):
    rows = []
    for i in memo["held"]:
        ids = np.random.default_rng([18904, seed, i]).choice(
            memo["sizes"][i], (2, 128), replace=False
        )
        rows.append(
            [extract(x, memo["idx"][i]) for x in memo["x"][memo["edges"][i] + ids]]
        )
    pairs = [
        [np.stack([v[side][item] for v in rows]) for item in range(4)]
        for side in range(2)
    ]
    iu = np.triu_indices(len(rows), 1)
    refs = [normalize(np.stack([blocks(y, y)[iu] for y in p[:2]])).T for p in pairs]
    u, v = [p[2].astype(float) for p in pairs]
    values = []
    for j, scales in enumerate(memo["scales"]):
        arm = []
        for scale in scales.values():
            a = u[:, j] * scale
            b = v[:, j] * scale
            err = abs(a.astype("f") / scale - u[:, j]).max()
            arm.append(np.r_[assess(a, b, refs), err])
        values.append(arm)
    return seed, (
        np.array(values),
        np.stack([p[-1] for p in pairs]),
        assess(pairs[0][0], pairs[1][0], refs),
    )


def extract(x, idx):
    a = expression(pad(x))
    mean = a.mean(0, dtype=float)
    f = memo["stats"]
    q = (a - f["mean"]) @ f["components"].T
    ref = np.sort((q - q.mean(0)) @ f["directions"], axis=0).ravel()
    y = []
    error = []
    for m in memo["models"]:
        z = m.encode(x)
        y.append(m.coordinates(z))
        h = m.chart.cross.expand(z[: m.chart.main])
        d = m.field.codec.model.codec.restore_mean(h) - mean
        error.append([abs(d).mean(), np.mean(d * d), abs(d[idx]), d[idx] ** 2])
    return mean, ref, np.stack(y), np.array(error)


def split(sizes, n_bg, held, orig, seed):
    keep = np.setdiff1d(np.arange(len(sizes)), held)
    which = np.repeat(np.arange(len(sizes)), sizes)
    rows = np.flatnonzero(np.isin(which, keep))
    lines = np.r_[rows, len(which) + np.arange(n_bg)]
    overlap = np.isin(lines, orig)
    k = min(8192, len(lines) // 2)
    rng = np.random.default_rng(seed)
    ev = np.r_[
        np.flatnonzero(overlap),
        rng.choice(np.flatnonzero(~overlap), k - overlap.sum(), replace=False),
    ]
    assert not np.isin(which[rows], held).any()
    return keep, rows, lines, ev


def fold(panel, d, index, held, bg, x, idx, sizes, genes, workers):
    path = d / f"fold_{index}.npz"
    if path.exists():
        with np.load(path) as q:
            assert np.array_equal(q["held"], held)
            return list(q["arms"]), q["values"]
    seed = 13700
    original = np.load(root / panel / "training.npz")
    orig = original["evaluator_rows"]
    keep, rows, lines, ev = split(sizes, len(bg), held, orig, 19110 + index)
    data = Selected(x, rows)
    tr = {}
    print(panel, index, len(held), len(keep), len(data))
    parent = fit_local(
        bg,
        data,
        idx[keep],
        sizes[keep],
        genes,
        seed=seed,
        workers=workers,
        keep=tr,
        budget=base_budget(len(genes)),
        evaluator_rows=ev,
        progress=print,
    )
    assert not np.intersect1d(lines[tr["encoder_rows"]], orig).size
    b = parent.field.codec.model.codec
    rank = b.extra.shape[1]
    means = original["full"][:, 0, : len(genes)]
    np.testing.assert_allclose(means[keep], tr["full"][:, 0, : len(genes)], atol=1e-5)
    seen = response_axes(b, b.avg, means, idx, count=rank)
    r = np.random.default_rng(19120 + index).normal(size=b.extra.shape)
    r -= b.basis.axes @ (b.basis.axes.T @ r)
    random = np.linalg.qr(r)[0]
    pdata = profile_bank(b.basis, bg, data, sizes[keep], tr, workers=workers)
    models = []
    scales = []
    for key, extra in zip(methods, [b.extra, seen, random], strict=True):
        c0 = replace(b, extra=extra)
        c = measurements(c0, loss_table(c0, tr["controls"], "blend"), 4320)
        psi = AllocatedFlow.with_codec(parent, tr, c)
        omega = OmegaFlow.fit_from(psi, tr, 8, 128)
        m = ProfileFlow.fit_from(omega, tr, pdata)
        models.append(m)
        scales.append(bank(c, c.take(tr["controls"]), m.field.scale))
        print(panel, index, key, rank, m.width)
    arms = list(scales[0])
    assert all(list(s) == arms for s in scales)
    memo.update(
        x=x,
        idx=idx,
        held=held,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        models=models,
        scales=scales,
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    with get_context("fork").Pool(workers) as pool:
        result = dict(jobs(pool, trial, list(range(8))))
    memo.clear()
    v, e, a = [np.stack(q) for q in zip(*[result[i] for i in range(8)], strict=True)]
    assert (
        np.isfinite(v).all() and np.isfinite(e).all() and abs(v[..., -1]).max() < 1e-5
    )
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        arms=arms,
        methods=methods,
        rank=rank,
        width=m.width,
        held=held,
        names=genes[idx[held]],
        train=keep,
        encoder_rows=lines[tr["encoder_rows"]],
        values=v,
        errors=e,
        ref=a,
    )
    tmp.replace(path)
    print(
        panel,
        index,
        v.mean(0)[:, [0, arms.index("flat_0.05_0.05_1.0")], 0].round(3),
        a[:, 0].mean(),
    )
    return arms, v


def run(panel, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    valid = np.flatnonzero(sizes >= 256)
    folds = np.array_split(np.random.default_rng(18913).permutation(len(valid)), 3)
    arms, vs = zip(
        *[
            fold(panel, d, index, valid[q], bg, x, idx, sizes, genes, workers)
            for index, q in enumerate(folds)
        ],
        strict=True,
    )
    assert arms[0] == arms[1] == arms[2]
    values = np.stack(vs, axis=1)
    np.savez(d / "train.npz", arms=arms[0], methods=methods, values=values)
    return arms[0], values.mean((0, 1))


if __name__ == "__main__":
    a, b = zip(
        *[run(panel, int(os.getenv("WORKERS", 5))) for panel in ["H1", *panels]],
        strict=True,
    )
    assert a[0] == a[1] == a[2]
    v = choose(a[0], np.stack(b)[:, 0])
    (out / "decision.json").write_text(json.dumps(v, indent=2))
    print(v["chosen"])
