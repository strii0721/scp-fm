"""Decompose the recognition gap under the same nested validation populations."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_186 import out as ref
from src.cli.pop_fm.exp_186 import score
from src.cli.pop_fm.exp_189 import (
    expression,
    jobs,
    load,
    memo,
    out,
    pad,
    panels,
    partition,
    profiles,
)
from src.cli.scp_fm.exp_151 import holm

keys = [
    "mean",
    "raw",
    "flow",
    "new",
    "decoded",
    "linear",
    "projected",
    "residual",
    "pca",
    "shape",
    "physical",
]


def maps(x):
    m = memo["model"]
    z = m.encode(x)
    u = m.coordinates(z)
    c = m.chart
    b = m.field.codec.model.codec
    h = c.cross.expand(z[: c.main])
    parts = b.base_value(h)
    actual = b.restore_mean(h)
    np.testing.assert_allclose(actual, m.lift(u)[0][: len(m.genes)], atol=1.0e-4)
    return [
        expression(pad(x)).mean(0, dtype=float),
        z,
        u,
        u * memo["change"],
        actual,
        b.restore_mean(h, correct=False),
        parts,
        actual - parts,
        u[c.start : c.j],
        u[c.j + 1 :],
        u * memo["physical"],
    ]


def test(seed):
    x = memo["x"]
    blocks = {}
    for size, valid in memo["blocks"]:
        rows = []
        for i in valid:
            ids = np.random.default_rng([18600, seed, i]).permutation(memo["sizes"][i])
            ind = np.stack([ids[:size], ids[-size:][::-1]])
            rows.append([maps(q) for q in x[memo["edges"][i] + ind]])
        blocks[size] = np.stack(
            [
                cdist(
                    np.stack([a[k] for a, b in rows]), np.stack([b[k] for a, b in rows])
                )
                for k in range(len(keys))
            ]
        )
    return seed, blocks


def run(panel, chosen, workers):
    d = out / panel
    t = np.load(d / "train.npz")
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    full = max(
        k["n"]
        for k in json.loads((ref / panel / "summary.json").read_text())
        if k["valid"] == len(valid)
    )
    blocks = [(n, valid) for n in sorted({128, full})]
    change = t["scales"][list(t["arms"]).index(chosen)]
    physical = t["scales"][list(t["arms"]).index("physical_1.0")]
    memo.update(
        model=load("comp5158", profiles / panel),
        x=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        blocks=blocks,
        change=change,
        physical=physical,
    )
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, test, list(range(12))))
    memo.clear()
    result = []
    for n, _ in blocks:
        a = np.stack([data[i][n] for i in range(12)], axis=1)
        old = np.load(ref / panel / f"{n}.npz")
        np.testing.assert_array_equal(genes[idx[valid]], old["names"])
        for j, key in enumerate(keys[:3]):
            np.testing.assert_allclose(
                a[j], old["distance"][list(old["keys"]).index(key)], atol=1.0e-8
            )
        v = np.stack([score(x) for x in a])
        np.savez(
            d / f"valid_{n}.npz", distance=a, scores=v, names=old["names"], keys=keys
        )
        print(panel, n, v[:, 0].round(5))
        for k in ["flow", "new", "decoded", "mean"]:
            result.append((panel, n, k, v[keys.index(k), 1]))
    return result


if __name__ == "__main__":
    chosen = json.loads((out / "decision.json").read_text())["chosen"]
    results = [
        v
        for panel in ["H1", *panels]
        for v in run(panel, chosen, int(os.getenv("WORKERS", 6)))
    ]
    t = [
        dict(panel=s, n=n, key=k, p=float(v), adjusted=float(u))
        for (s, n, k, v), u in zip(
            results, holm(np.array([v[-1] for v in results])), strict=True
        )
    ]
    (out / "holm.json").write_text(json.dumps(t, indent=2))
    print("checked", chosen)
