"""Training-fold test of sharing axes under matched second-moment budgets."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_239 import (
    load,
    locations,
    moments,
    screens,
    train_seeds,
)
from src.cli.pop_fm.exp_239 import out as parent
from src.nn.pop_fm.beta.compact.diagonal import axes, fit_graph

out = parent.parent / "exp_242"
heads = [8, 16, 24, 48]
styles = ["ordered", "energy", "joint", "robust"]
keys = [(k, u) for k in heads for u in (styles if k != 48 else ["ordered"])]


def extract(c):
    x = c[..., 7:48, 7:48]
    r = np.sqrt(np.diagonal(x, axis1=-2, axis2=-1).clip(1e-7))
    return np.stack([x, x / r[..., None, :] / r[..., :, None]], -3)


def loss(c, y):
    a, b = map(extract, (c, y))
    return np.stack(
        [((b - t) ** 2).sum((-2, -1)) for t in [a, np.roll(a, 1, axis=1)]], 2
    )


def run(panel):
    m = load("m2816", train_seeds[0], panel)
    with np.load(locations(train_seeds[0], panel)["fit"] / "training.npz") as f:
        _, v = moments(m, f["full"])
    fold = np.random.default_rng(24201).permutation(len(v)) % 5
    values = np.empty((len(v), 8, len(keys), 2, 2))
    for i in range(5):
        fit = v[fold != i]
        held = np.roll(v[fold == i, 1:], (-1, -1), axis=(2, 3))
        basis = {style: axes(fit[:, 0], style) for style in styles}
        for j, (k, u) in enumerate(keys):
            g = fit_graph(fit[:, 1:], m.codec.basis.log_depth, k, basis[u])
            y = g.approximate(held)
            if k == 48:
                # Rounded uncentred float32 moments can yield a tiny negative
                # eigenvalue for draws from fewer than 49 distinct cells.
                ell = np.linalg.eigvalsh(held)[..., 0]
                discrepancy = abs(y - held).max(axis=(-2, -1))
                print(
                    "completion",
                    panel,
                    i,
                    ell.min(),
                    discrepancy.max(),
                    int((ell <= 1e-7).sum()),
                )
                assert ell.min() > -1e-4 and np.linalg.eigvalsh(y).min() > -1e-9
                assert np.all(discrepancy <= 1e-6 + 2 * np.maximum(-ell, 1e-8))
            values[fold == i, :, j] = loss(held, y)
        print(panel, i, flush=True)
    assert np.isfinite(values).all()
    np.savez(
        out / (panel + ".npz"),
        values=values,
        fold=fold,
        heads=[k for k, _ in keys],
        styles=[s for _, s in keys],
    )
    r = values.mean((0, 1))
    return r / r[0]


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(int(os.getenv("WORKERS", 2))) as pool:
        rows = np.stack(pool.map(run, screens))
    risk = np.average(rows, axis=0, weights=[2, 1, 1])
    chosen = {}
    for k in heads:
        ids = [j for j, t in enumerate(keys) if t[0] == k]
        pick = min(ids, key=lambda j: risk[j, 0, 0])
        chosen[k] = keys[pick][1]
        for j in ids:
            print(keys[j], rows[:, j, 0, 0].round(6), risk[j].ravel().round(6))
    print(chosen)
    (out / "selected.json").write_text(json.dumps(chosen, indent=2))
