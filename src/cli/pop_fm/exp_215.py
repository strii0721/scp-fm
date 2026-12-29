"""Cross-fit the response basis and screen competing inverse estimators."""

import json
import os
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_211 import load, panels, root
from src.nn.pop_fm.beta.compact.sparse_mean import robust_scale, settings
from src.nn.pop_fm.beta.sparse.adaptive import response_axes

out = root.parent / "exp_215"
keys = ["m1280", "m2816", "m4320"]
variants = ["pair", "linear", *settings]
metrics = [
    "sse",
    "off",
    "direct",
    "abs",
    "max",
    "tail",
    "false",
    "raw",
    "clip",
    "scale",
]


def codec(b, v):
    if v not in variants:
        raise ValueError("Unknown calibration")
    return replace(b, strategy=v if v in ["pair", "linear"] else "sparse_" + v)


def measure(b, x, z, idx):
    # x contains mean values only, z is a measured full population code.
    y = b.restore_mean(z, clip=False)
    bounded = y.clip(0, 9.211)
    cut = b.extra.shape[1] + b.exact
    factor = robust_scale(z[..., cut : b.n_mean].reshape(-1, b.n_mean - cut)).reshape(
        x.shape[:2]
    )
    sq = (x - bounded) ** 2
    direct = sq[np.arange(len(idx)), :, idx]
    nontarget = sq.copy()
    nontarget[np.arange(len(idx)), :, idx] = 0
    active = abs(x - b.avg) > np.maximum(0.1, 4 * b.noise)
    pred = abs(bounded - b.avg) > np.maximum(0.1, 4 * b.noise)

    def check(w):
        return abs(
            b.combine(w, z[..., b.depth_index :])[..., : b.depth_index]
            - z[..., : b.depth_index]
        ).max(-1)

    return np.stack(
        [
            sq.sum(-1),
            nontarget.sum(-1),
            direct,
            np.sqrt(direct),
            np.sqrt(nontarget.max(-1)),
            np.sum(nontarget * (nontarget > 0.1**2), -1),
            np.sum(pred & ~active, -1),
            check(y),
            check(bounded),
            factor,
        ],
        axis=-1,
    )


def run(panel):
    path = out / panel
    path.mkdir(exist_ok=True, parents=True)
    tr = np.load(root / panel / "training.npz")["full"][:, :5]
    buckets = np.array_split(np.random.default_rng(21500).permutation(len(tr)), 3)
    val = np.empty((len(tr), len(keys), len(variants), 4, len(metrics)))
    folds = np.empty(len(tr), int)
    for i, k in enumerate(keys):
        m = load(k, panel)
        model = m.field.codec.model
        idx = model.train["idx"]
        g = len(m.genes)
        for fold, subset in enumerate(buckets):
            folds[subset] = fold
            ids = np.setdiff1d(np.arange(len(tr)), subset)
            b = model.codec
            basis = response_axes(b, b.avg, tr[ids, 0, :g], idx[ids], 16)
            b = replace(b, extra=basis)
            z = b.take(tr[subset, 1:])
            for j, v in enumerate(variants):
                val[subset, i, j] = measure(
                    codec(b, v), tr[subset, 1:, :g], z, idx[subset]
                )
            print(
                panel, k, fold, val[subset, i].mean((0, 2))[:, 0].round(4), flush=True
            )
    assert np.isfinite(val).all() and val[..., 7].max() < 0.005
    np.savez(
        path / "cv.npz",
        values=val,
        folds=folds,
        idx=idx,
        keys=keys,
        arms=variants,
        metrics=metrics,
    )
    s = val.mean((0, 3))
    return s / s[:, 0:1].clip(1e-12)


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        r = np.stack(pool.map(run, ["H1", *panels]))
    scores = r.mean((0, 1))[:, [0, 3]]
    i = scores.mean(1).argmin()
    j = scores[:, 0].argmin()
    report = dict(
        arms=variants,
        metrics=metrics,
        score=scores.tolist(),
        chosen=variants[i],
        minimum=variants[j],
        details=r.tolist(),
    )
    (out / "decision.json").write_text(json.dumps(report, indent=2))
    print(variants[i], variants[j], scores)
