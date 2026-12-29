"""Measure stochastic readout noise at fixed versus freshly resampled endpoints."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_244 import out as factors
from src.cli.scp_fm.exp_233 import locations, partition
from src.cli.scp_fm.exp_251 import bank
from src.cli.scp_fm.exp_253 import folder, load, screens
from src.cli.scp_fm.exp_253 import out as old
from src.cli.scp_fm.panel_eval import describe, jobs
from src.evaluation.pop_fm.nested_variance import components, names
from src.nn.pop_fm.beta.compact.gaussian import Gaussian, IndependentReader

out = old.parent / "exp_263"
memo = {}
arms = ["joint", "iid"]
keys = "mean var zero corr props local detected proj cen depth".split()


def summary(y):
    d = describe(y, memo["stats"])
    d["cen"] = d["proj"] - d["proj"].mean(0)
    d["depth"] = np.sort(d["depth"])
    return [d[k] for k in keys]


def job(task):
    a, r = task
    j = memo["chosen"][a]
    sl = slice(2 * r, 2 * r + 2)
    rows = memo["rows"][j, sl]
    code = memo["z"][j, sl]
    x = memo["x"]
    if r == 0:
        m = memo["models"][0]
        np.testing.assert_allclose(
            m.coordinates(m.encode(x[rows[0]])), code[0], atol=3e-4
        )
    real = [summary(x[v]) for v in rows]
    actual = [np.stack(q) for q in zip(*real, strict=True)]
    result = []
    for m in memo["models"]:
        draws = [
            [
                summary(m.decode(z, seed=26300 + 100 * a + 4 * r + 2 * i + h))
                for h in range(2)
            ]
            for i, z in enumerate(code)
        ]
        result.append(
            [
                components(ref, np.array([[y[l] for y in pair] for pair in draws]))
                for l, ref in enumerate(actual)
            ]
        )
    return task, np.array(result)


def run(panel, workers):
    file = out / (panel + ".npz")
    if file.is_file():
        return
    seed = 13700
    path = folder(seed, panel, "m2816")
    _, x, idx, _, genes = partition(panel, "train", True)
    m = load("m2816", seed, panel)
    with np.load(path / "train.npz") as f, np.load(bank(seed, panel)) as b:
        np.testing.assert_array_equal(f["names"], genes[idx])
        np.testing.assert_array_equal(b["idx"], idx)
        z = f["target"][:, :12]
        rows = b["ref"][:, :12]
    chosen = np.sort(np.random.default_rng(26300).choice(len(idx), 24, replace=False))
    reader = IndependentReader(m, Gaussian.load(factors / panel / "examples.npz"))
    stats = dict(np.load(locations(seed, panel)["fit"] / "statistics.npz"))
    memo.update(z=z, rows=rows, x=x, models=[m, reader], stats=stats, chosen=chosen)
    v = np.empty((len(chosen), 6, len(arms), len(keys), len(names)))
    with get_context("fork").Pool(workers) as pool:
        for k, a in jobs(pool, job, list(np.ndindex(*v.shape[:2]))):
            v[k] = a
    memo.clear()
    np.testing.assert_array_equal(v[:, :, 0, :, 3], v[:, :, 1, :, 3])
    assert np.isfinite(v).all()
    np.savez(
        file, targets=genes[idx[chosen]], values=v, keys=keys, arms=arms, terms=names
    )
    a = v.mean((0, 1))
    print(panel, (a[:, :, :3] / a[:, :, 3:4]).round(4), flush=True)


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    for panel in sys.argv[1:] or screens:
        run(panel, int(os.getenv("WORKERS", 5)))
    print("checked variance identities")
