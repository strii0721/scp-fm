"""Test higher-order constraints on genuine count readouts and integer contrasts."""

import os
import sys
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_176 import features, source
from src.cli.pop_fm.exp_178 import keys, load, out, panels, root
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.exp_168 import out as previous
from src.cli.scp_fm.panel_eval import aux, describe, draw_seed, jobs
from src.cli.scp_fm.screens import partition
from src.evaluation.pop_fm.parity import make_pair, pairs
from src.evaluation.pop_fm.parity import values as contrast
from src.nn.pop_fm.beta.compact.switches import adjust

memo = {}
strengths = [0.0, 0.5, 1.0]
arms = [keys[0]] + [k + "_" + str(s) for k in keys[1:] for s in strengths]
bands = ["first", "middle", "late", "mixed"]


def generate(m, key, z, draw):
    if key == "comp5158":
        yield m.decode(z, draw, strength=0.1)
        return
    full, h = m.lift(z)
    reader = m.codec.reader(h, draw, 128)
    a = reader.marginal(full)
    target = m.spectral_at(z)
    for s in strengths:

        def move(v, d):
            return m.chart.spectrum.solve(v, d, target, s)[0]

        y = reader.shape(a, full, projection=move if s else None)
        u = adjust(y, m.codec.basis.axes, m.chart.profile, m.profile_at(z), draw, 0.1)[
            0
        ]
        yield u


def higher(t):
    a = t["proj"]
    z = (a - a.mean(0)) / a.std(0).clip(1.0e-7)
    u = z * z
    return np.stack([(u * z).mean(0), (u * u).mean(0)])


def job(task):
    i, seed = task
    ids = np.random.default_rng([12601, i, 128, seed, 0]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    x = memo["cells"][memo["edges"][i] + ids]
    j = memo["idx"][i]
    ref = [describe(a, memo["stats"]) for a in x]
    real = list(map(higher, ref))
    draw = draw_seed(i, seed, 0)
    scores = []
    codes = []
    for name, m in memo["models"].items():
        z = np.stack([m.encode(c) for c in x])
        u, v = [m.coordinates(t) for t in z]
        codes.append((z, np.stack([u, v])))
        for q, y in enumerate(generate(m, name, u, draw)):
            if task == memo["tasks"][0] and name != "comp5158":
                np.testing.assert_array_equal(
                    m.decode(u, draw, spectral=strengths[q]), y
                )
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
                    for w, k in zip(ref, real)
                ]
            )
    return task, (np.stack(scores), codes)


def recall(x):
    ans = []
    for w in x.reshape(len(seeds), -1, 2, x.shape[-1]):
        d = cdist(w[:, 0], w[:, 1])
        ans.append([q.argmin(1) == np.arange(len(q)) for q in (d, d.T)])
    return np.asarray(ans)


def readout(panel, workers):
    d = out / panel
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    valid = np.flatnonzero(sizes >= 256)
    tasks = [(i, s) for s in seeds for i in valid]
    memo.update(
        models={k: load(k, d) for k in keys},
        cells=x,
        idx=idx,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        stats=dict(np.load(root / panel / "statistics.npz")),
        tasks=tasks,
    )
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, job, tasks))
    v = np.stack([data[t][0] for t in tasks]).reshape(
        len(seeds), len(valid), len(arms), 2, -1
    )
    hits = np.stack(
        [
            [recall(np.stack([data[t][1][j][i] for t in tasks])) for i in range(2)]
            for j in range(len(keys))
        ]
    )
    h = np.load(previous / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], h["names"])
    np.testing.assert_allclose(
        v[:, :, 0, :, :16], h["values"][:, :, 0, :, :16], atol=1e-7
    )
    np.testing.assert_allclose(v[:, :, 0, :, :16], v[:, :, -3, :, :16], atol=1.0e-6)
    assert np.isfinite(v).all()
    np.savez(
        d / "evaluation.npz",
        values=v,
        arms=arms,
        hits=hits,
        keys=keys,
        names=genes[idx[valid]],
        seeds=seeds,
    )
    print(panel, "verified", v.mean((0, 1))[:, :, [1, 2, 16]].round(6))
    memo.clear()


def example(b, bg, task):
    i, k = task
    if k != "mixed":
        return source(b, bg, (i, k, 512))
    # A new, unordered triple outside the originally used test directions.
    rng = np.random.default_rng([17805, i])
    ids = rng.choice(len(bg), 32, replace=False)
    w = b.basis.axes[
        :,
        rng.choice(
            np.setdiff1d(np.arange(7, 48), [8, 9, 10, 32, 33, 34]), 3, replace=False
        ),
    ].astype(float)
    return make_pair(bg[ids], pairs(b.avg, w, i, 512)), w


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
        for x, y in zip(
            generate(m, key, u, draw), generate(m, key, v, draw), strict=True
        ):
            d = contrast(np.stack([features(a) @ w for a in [x, y]]), center, sd)
            ref.append(
                np.r_[r[0] - r[1], d[0] - d[1], np.linalg.norm(v - u), np.mean(x != y)]
            )
    return task, np.stack(ref)


def stress(panel, workers):
    d = out / panel
    memo.update(models={k: load(k, d) for k in keys}, bg=partition(panel, "train")[0])
    tasks = [(i, k) for i in range(8) for k in bands]
    with get_context("fork").Pool(workers) as pool:
        rows = dict(jobs(pool, parity, tasks))
    v = np.stack([rows[k] for k in tasks]).reshape(8, len(bands), len(arms), -1)
    assert np.isfinite(v).all()
    np.savez(d / "contrast.npz", values=v, arms=arms, bands=bands)
    print(panel, "contrast", v.mean(0)[:, :, [1, 3]].round(6))
    memo.clear()


if __name__ == "__main__":
    fn = stress if "stress" in sys.argv else readout
    for panel in [k for k in sys.argv[1:] if k != "stress"] or ["H1", *panels]:
        fn(panel, int(os.getenv("WORKERS", 7)))
