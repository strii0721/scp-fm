"""Select budgeted second moment projections using training conditions only."""

import json
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_195 import load, panels, root
from src.cli.scp_fm.exp_195 import out as prev
from src.nn.pop_fm.beta.compact import Graph
from src.nn.pop_fm.beta.compact.cross_projection import CrossProjection
from src.nn.pop_fm.beta.completion import covariance

out = root.parent / "exp_205"
budgets = [41, 82, 164, 246, 328]
schemes = {
    "largest": dict(mode="select"),
    "pca": {},
    "mixed": dict(mix=0.5),
    "between": dict(mix=0.95),
    "standard": dict(normalize=True),
    "std_between": dict(mix=0.95, normalize=True),
}
names = ["graph", "empty", *schemes]
metrics = [
    "same",
    "independent",
    "whole",
    "energy",
    "min_eigen_raw",
    "repair",
    "min_eigen_after",
    "head",
]


def training(panel, m):
    b = m.field.codec.model.codec
    z = b.take(np.load(root / panel / "training.npz")["full"]).astype(float)
    j = b.depth_index
    return covariance(z, z[..., b.n_mean : j], j, b.basis.log_depth)


def errors(ref, pred, prior):
    x = ref[:, 1::2]
    y = ref[:, 2::2]
    loss = lambda a, b: np.sum((a - b) ** 2, axis=(-1, -2))
    whole = ref[:, 0:1]
    avg = lambda w: np.mean(w, axis=1)
    eig = lambda w: np.linalg.eigvalsh(w).min((-1, -2))
    head = np.r_[-1, 0, 1, 2, 3, 4, 5, 6]
    delta = pred - x
    err = np.max(abs(delta[..., head, :][..., :, head]), axis=(1, 2, 3))
    ans = np.stack(
        [
            avg(loss(pred, x)),
            avg(loss(pred, y)),
            avg(loss(pred, whole)),
            avg(loss(pred, 0)),
            eig(prior),
            avg(loss(pred, prior)),
            eig(pred),
            err,
        ],
        -1,
    )
    assert np.min(ans[:, -2]) > -1e-6 and err.max() < 1e-6 and np.isfinite(ans).all()
    return ans


def select(train, ld, k, key):
    if key in ("empty", "graph"):
        return Graph.learn(train, ld, 0 if key == "empty" else k // 41)
    return CrossProjection.learn(train, ld, k, **schemes[key])


def assess(train, held, ld):
    x = held[:, 1::2]
    results = []
    for key in names:
        bank = select(train, ld, max(budgets), key) if key in schemes else None
        rows = []
        for k in budgets:
            if bank is None:
                graph = select(train, ld, k, key)
                p = graph.approximate(x)
                rows.append(errors(held, p, p))
            else:
                graph = bank.shorten(k)
                p = graph.approximate(x)
                rows.append(errors(held, p, graph.approximate(x, fix=False)))
        results.append(np.stack(rows, axis=1))
    return np.stack(results, 1)


def fit(panel):
    m = load("top16", prev / panel)
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    ld = m.codec.basis.log_depth
    ref = training(panel, m)
    rng = np.random.default_rng(205)
    v = np.empty((len(ref), len(names), len(budgets), len(metrics)))
    folds = np.empty(len(ref), int)
    for i, held in enumerate(np.array_split(rng.permutation(len(ref)), 3)):
        keep = np.setdiff1d(np.arange(len(ref)), held)
        v[held] = assess(ref[keep, 1:], ref[held], ld)
        folds[held] = i
        print(panel, i, "ok")
    assert np.isfinite(v).all()
    np.savez(
        d / "cv.npz",
        values=v,
        folds=folds,
        schemes=names,
        budgets=budgets,
        metrics=metrics,
        idx=m.field.codec.model.train["idx"],
    )
    base = v.mean(0)[..., :3]
    return (base / base[:1]) @ np.array([0.5, 0.25, 0.25])


if __name__ == "__main__":
    with get_context("fork").Pool(3) as pool:
        v = np.stack(pool.map(fit, ["H1", *panels]))
    avg = v.mean(0)
    new = {
        k: names[2 + int(np.argmin(a[2:]))] for k, a in zip(budgets, avg.T, strict=True)
    }
    print(names, avg.round(4), new)
    (out / "decision.json").write_text(
        json.dumps(
            dict(
                schemes=names,
                budgets=budgets,
                panels=v.tolist(),
                mean=avg.tolist(),
                proposed=new,
            ),
            indent=2,
        )
    )
