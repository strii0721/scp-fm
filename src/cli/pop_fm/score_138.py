"""Disjoint validation of the preselected residual measurements, without a decoder."""

import json
import os
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_138 import dot_ratio, out, root
from src.cli.pop_fm.score_096 import seeds
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.allocation import Constrained
from src.nn.scp_fm.chi import LocalFlow

memo = {}
metrics = [
    "input_mean_l2",
    "independent_mean_l2",
    "direct_rmse_sq",
    "indirect_sq",
    "projection_loss",
    "clip",
    "raw_hit",
    "inverse_hit",
    "mean_hit",
    "direct_mae",
    "independent_direct_mae",
    "max_peak",
]


def pair(task):
    i, seed, r = task
    rng = np.random.default_rng([12601, i, 128, seed, r])
    j = memo["edges"][i] + rng.choice(memo["sizes"][i], (2, 128), replace=False)
    assert len(np.unique(j)) == 256
    return np.stack(
        [expression(pad(x)).mean(0, dtype=float) for x in memo["x"][j]]
    ).astype("f")


def collect(panel):
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    sel = np.flatnonzero(sizes >= 256)
    memo.update(edges=np.r_[0, np.cumsum(sizes)], sizes=sizes, x=x)
    tt = [(i, s, r) for s in seeds for r in range(2) for i in sel]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "5"))) as pool:
        v = np.stack(pool.map(pair, tt)).reshape(6, len(sel), 2, -1)
    return idx[sel], v


def hit(x):
    results = []
    for a in x:
        d = cdist(a[:, 0], a[:, 1])
        results.append(
            np.stack([p.argmin(1) == np.arange(len(a)) for p in [d, d.T]], axis=-1)
        )
    return np.stack(results)


def check(b, idx, truth):
    # The final dimension of the tail contains no mean features. Dummy values
    # cannot affect this experiment: decode only the location section.
    n = len(idx)
    x = truth.astype(float)
    z = b.combine(x, np.zeros((*x.shape[:-1], b.width - b.depth_index), dtype="f"))
    old = b.restore_mean(z, clip=False)
    y = old.clip(0, 9.211)
    i = np.arange(n)
    mse = lambda v: np.sum(v * v, axis=-1)
    l2 = lambda v: np.sqrt(mse(v))
    matched = y - x
    independent = y - x[:, :, ::-1]
    proj = matched @ b.directions
    masked = independent.copy()
    masked[:, i, :, idx] = 0
    dt = matched[:, i, :, idx].transpose(1, 0, 2)
    da = independent[:, i, :, idx].transpose(1, 0, 2)
    u = np.stack(
        [
            l2(matched),
            l2(independent),
            dt * dt,
            mse(masked),
            l2(proj),
            l2(y - old),
            hit(z[..., : b.depth_index]),
            hit(y),
            hit(x),
            abs(dt),
            abs(da),
            np.max(abs(matched), axis=-1),
        ],
        axis=-1,
    )
    dots = []
    for t, r in zip(x, y, strict=True):
        dots.append(
            [
                dot_ratio(r[:, j] - b.avg, t[:, j] - b.avg, t[:, 1 - j] - b.avg, idx)
                for j in range(2)
            ]
        )
    return u, np.asarray(dots)


def run(panel="H1"):
    dest = out / panel
    dest.mkdir(parents=True, exist_ok=True)
    best = json.loads((out / "selection.json").read_text())["best"]
    m = LocalFlow.load(root / panel / "model")
    b = m.field.codec.model.codec
    names = []
    values = []
    ratios = []
    widths = []
    idx, truth = collect(panel)
    for name, r in best.items():
        v = Constrained.make(b, r["layout"], r["order"], r["strategy"], r["enforce"])
        for tag, w in [
            (name, v),
            (name + "_toggle", replace(v, enforce=not v.enforce)),
            (name + "_linear", replace(v, strategy="linear")),
        ]:
            s, d = check(w, idx, truth)
            q = s.mean((0, 1, 2))
            q[2] = np.sqrt(q[2])
            print(tag, q[[0, 1, 2, 4, 6, 7, 8, 9]].round(5), round(d.mean(), 5))
            names.append(tag)
            widths.append(m.width - b.n_mean + w.n_mean)
            values.append(s)
            ratios.append(d)
    np.savez(
        dest / "validation.npz",
        metrics=metrics,
        arms=names,
        idx=idx,
        values=np.stack(values),
        dot=np.stack(ratios),
        widths=widths,
    )


if __name__ == "__main__":
    run()
