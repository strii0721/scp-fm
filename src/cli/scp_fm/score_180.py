"""Score the frozen leading-axis decoder at the same endpoints as EXP_178."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.score_178 import (
    aux,
    bands,
    contrast,
    describe,
    draw_seed,
    example,
    features,
    higher,
    jobs,
    partition,
    score,
    seeds,
)
from src.cli.scp_fm.exp_180 import keys, load, out, panels, root, trained

memo = {}


def decode(m, key, u, draw):
    if key == keys[0]:
        return m.decode(u, draw, strength=0.1)
    return m.decode(u, draw, preserve=7)


def test(task):
    i, seed = task
    ids = np.random.default_rng([12601, i, 128, seed, 0]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    a, b = memo["cells"][memo["edges"][i] + ids]
    j = memo["idx"][i]
    ref = [describe(c, memo["stats"]) for c in (a, b)]
    real = list(map(higher, ref))
    scores = []
    for name, m in memo["models"].items():
        u = m.coordinates(m.encode(a))
        y = decode(m, name, u, draw_seed(i, seed, 0))
        pred = describe(y, memo["stats"])
        h = higher(pred)
        cycle = np.linalg.norm(m.coordinates(m.encode(y)) - u)
        t = pred["mean"][j] - ref[0]["mean"][j]
        scores.append(
            [
                np.r_[
                    score(pred, w),
                    aux(pred, w),
                    np.sqrt(np.mean((h - k) ** 2, axis=1)),
                    t,
                    cycle,
                ]
                for w, k in zip(ref, real, strict=True)
            ]
        )
    return task, np.stack(scores)


def parity(task):
    b = memo["models"]["comp5158"].field.codec.model.codec
    cells, w = example(b, memo["bg"], task)
    t = np.stack([features(h) @ w for h in cells])
    center = t[0].mean(0)
    sd = t[0].std(0)
    r = contrast(t, center, sd)
    draw = 17609 + task[0]
    ref = []
    for key, m in memo["models"].items():
        z = np.stack([m.encode(a) for a in cells])
        z[1, : m.chart.main + 32] = z[0, : m.chart.main + 32]
        j = m.chart.core.width
        z[1, j : j + 128] = z[0, j : j + 128]
        u, v = [m.coordinates(h) for h in z]
        x, y = [decode(m, key, state, draw) for state in (u, v)]
        d = contrast(np.stack([features(a) @ w for a in (x, y)]), center, sd)
        ref.append(
            np.r_[r[0] - r[1], d[0] - d[1], np.linalg.norm(v - u), np.mean(x != y)]
        )
    return task, np.stack(ref)


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    bg, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    tasks = [(i, s) for s in seeds for i in valid]
    items = [(i, k) for i in range(8) for k in bands]
    memo.update(
        models={k: load(k, trained / panel) for k in keys},
        cells=x,
        idx=idx,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        bg=partition(panel, "train")[0],
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    with get_context("fork").Pool(workers) as pool:
        rows = dict(jobs(pool, parity, items))
        u = np.stack([rows[k] for k in items]).reshape(8, len(bands), len(keys), -1)
        assert np.isfinite(u).all()
        np.savez(d / "contrast.npz", values=u, arms=keys, bands=bands)
        data = dict(jobs(pool, test, tasks))
    v = np.stack([data[t] for t in tasks]).reshape(
        len(seeds), len(valid), len(keys), 2, -1
    )
    assert np.isfinite(v).all()
    np.savez(
        d / "readout.npz", values=v, arms=keys, names=genes[idx[valid]], seeds=seeds
    )
    memo.clear()
    print("scored", panel, v.mean((0, 1))[:, 0, [0, 1, 16]].round(6))


def check(panel):
    for key, other in [("contrast", "contrast"), ("readout", "evaluation")]:
        a = np.load(out / panel / (key + ".npz"))
        b = np.load(trained / panel / (other + ".npz"))
        if key == "readout":
            np.testing.assert_array_equal(a["names"], b["names"])
            np.testing.assert_array_equal(a["seeds"], b["seeds"])
        np.testing.assert_allclose(
            a["values"][:, :, 0], b["values"][:, :, 0], atol=1e-8
        )
        if key == "contrast":
            np.testing.assert_allclose(
                a["values"][:, :, :, 0:2],
                b["values"][:, :, [0, 3, 6, 9, 12, 15, 18], 0:2],
                atol=1e-8,
            )
    print("checked baseline", panel)


if __name__ == "__main__":
    if "check" in sys.argv:
        for panel in ["H1", *panels]:
            check(panel)
    else:
        for panel in sys.argv[1:] or ["H1", *panels]:
            run(panel, int(os.getenv("WORKERS", 6)))
