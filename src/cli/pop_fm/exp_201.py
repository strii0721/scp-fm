"""How much per-cell energy is needed just to reach the empirical transport threshold?"""

import os
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_169 import (
    jobs,
    normalized,
    reference,
    sample,
    seeds,
    setup,
    spec,
    state,
)
from src.cli.scp_fm.exp_184 import load, root
from src.cli.scp_fm.exp_184 import out as op
from src.evaluation.pop_fm.energy_budget import metrics

out = root.parent / "exp_201"
widths = [
    1,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    72,
    80,
    88,
    96,
    112,
    128,
    132,
    192,
    256,
    512,
    1024,
    1536,
    2048,
    2560,
    3072,
    4096,
    5120,
    6144,
    8192,
    12288,
    16384,
]
arms = ["control_pca", "ideal_rank", "control_gene", "ideal_gene", "row"]
memo = {}


def one(task):
    x = normalized(sample(task)[0])
    energy, values = metrics(x, memo["axis"], memo["genes"], widths)
    return task, (len(x), energy, values)


def run(workers):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    setup("validation")
    names = sorted(state["targets"])
    ref = np.load(reference / "strict.npz")
    np.testing.assert_array_equal(names, ref["names"])
    spec.update(target=np.zeros(len(names), dtype=int))
    m = load("base", op / "H1")
    g = len(m.genes)
    ctrl = np.load(root / "H1" / "training.npz")["controls"].astype(float)
    var = (ctrl[:, 2 * g : 3 * g] - ctrl[:, :g] ** 2).mean(0)
    memo.update(
        genes=np.argsort(-var), axis=np.linalg.qr(m.codec.basis.axes.astype(float))[0]
    )
    tasks = [(i, t, s, r) for s in seeds for r in range(2) for i, t in enumerate(names)]
    with get_context("fork").Pool(workers) as pool:
        table = dict(jobs(pool, one, tasks))
    n, e, v = [np.stack(q) for q in zip(*[table[k] for k in tasks], strict=True)]
    n = n.reshape(6, -1)
    e = e.reshape(6, -1)
    v = v.reshape(6, len(names), len(arms), len(widths), 4)
    assert np.isfinite(v[:, :, 1:]).all()
    np.testing.assert_array_equal(n, ref["n"])
    limit = ref["threshold"][0]
    np.savez(
        out / "bounds.npz",
        n=n,
        energy=e,
        values=v,
        names=names,
        arms=arms,
        widths=widths,
        threshold=limit,
    )
    u = v.mean((0, 1))
    for k, a in zip(arms, u, strict=True):
        print(
            k,
            a[widths.index(40)].round(4),
            [
                next(
                    (w for w, x in zip(widths, series, strict=True) if x <= limit), None
                )
                for series in a[:, 1:].T
            ],
        )


if __name__ == "__main__":
    run(int(os.getenv("WORKERS", 2)))
