"""Do composition fields read out into the integer population they summarize?"""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score, seeds
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.panel_eval import aux, describe, draw_seed, jobs
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.composition import Composition, groups
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_160"
memo = {}
options = ["composition", "waves"]
labels = ["psi"] + [
    k + "_" + role
    for k in options
    for role in ["tenth", "own", "ten", "shuffle", "training"]
]


def work(task):
    i, seed = task
    x = memo["cells"]

    def pair(j):
        ids = np.random.default_rng([12601, j, 128, seed, 0]).choice(
            memo["sizes"][j], (2, 128), replace=False
        )
        return x[memo["edges"][j] + ids]

    a, b = pair(i)
    j = memo["shuffle"][i]
    other = pair(j)[0]
    stats = memo["stats"]
    target = [describe(u, stats) for u in [a, b]]
    draw = draw_seed(i, seed, 0)
    m = memo["m"]
    t = time.perf_counter()
    y = m.decode(m.coordinates(m.encode(a)), draw)
    timers = [time.perf_counter() - t]
    axes = m.field.codec.model.codec.basis.axes
    arrays = [y]
    trace = [[0, 0]]
    reference = np.sort(y, axis=0)
    profiles = memo["profiles"]
    for key, op in profiles.items():
        z = op.encode(expression(pad(a)))
        s = op.encode(expression(pad(other)))
        train = memo["controls"][key]
        for strength, h in [(0.1, z), (1.0, z), (10.0, z), (1.0, s), (1.0, train)]:
            t = time.perf_counter()
            v, loss = adjust(y, axes, op, h, draw, strength=strength)
            timers.append(time.perf_counter() - t)
            np.testing.assert_array_equal(np.sort(v, axis=0), reference)
            np.testing.assert_array_equal(v.sum(1), y.sum(1))
            arrays.append(v)
            trace.append(loss)
    values = []
    errors = []
    q = memo["union"]

    def points(counts):
        return np.sort(q.values(expression(pad(counts))), axis=0)

    actual = np.stack([points(a), points(b)])
    for y0 in arrays:
        u = describe(y0, stats)
        values.append([np.r_[score(u, v), aux(u, v)] for v in target])
        errors.append(np.sqrt((((points(y0) - actual) / q.scale) ** 2).mean(1)))
    return task, np.stack(values), np.stack(errors), timers, trace


def fit(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    ctrl = partition(panel, "train", False)[0]
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    m = AllocatedFlow.load(previous / panel / "psi")
    np.testing.assert_array_equal(m.genes, genes)
    basis = m.field.codec.model.codec.basis
    train = np.load(root / panel / "training.npz")
    raw = expression(pad(ctrl[train["factor_rows"][:2048]]))
    prof = {k: Composition.fit(raw, basis.center, groups[k]) for k in options}
    for key, op in prof.items():
        op.save(d / (key + ".npz"))
    union = Composition.fit(raw, basis.center, tuple(range(6)))
    controls = {k: f.encode(raw) for k, f in prof.items()}
    valid = np.flatnonzero(sizes >= 256)
    order = np.random.default_rng(16000).permutation(valid)
    shuffle = dict(zip(order, np.roll(order, 1), strict=True))
    assert np.all(order != np.roll(order, 1))
    memo.update(
        profiles=prof,
        controls=controls,
        union=union,
        cells=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        shuffle=shuffle,
        m=m,
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    tasks = [(i, seed) for seed in seeds for i in valid]
    results = {}
    print(panel, len(raw), len(tasks), len(labels), flush=True)
    with get_context("fork").Pool(workers) as pool:
        for key, *v in jobs(pool, work, tasks):
            results[key] = v
    data = {
        k: np.array([results[t][j] for t in tasks]).reshape(
            len(seeds), len(valid), *np.shape(results[tasks[0]][j])
        )
        for j, k in enumerate(["values", "errors", "seconds", "trace"])
    }
    ref = np.load(previous / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[valid]], ref["names"])
    np.testing.assert_allclose(
        data["values"][:, :, 0],
        ref["values"][::2, :, list(ref["arms"]).index("psi")],
        atol=1.0e-7,
    )
    assert np.all(np.diff(data["trace"], axis=-1) < 1.0e-9)
    np.savez(
        d / "readout.npz",
        **data,
        arms=labels,
        metrics=ref["metrics"],
        names=ref["names"],
        seeds=seeds,
        shuffle=genes[idx[[shuffle[i] for i in valid]]],
    )
    (d / "audit.json").write_text(
        json.dumps(
            dict(
                control_rows=len(raw),
                tasks=len(tasks),
                columns_verified=True,
                seed=16000,
            )
        )
    )
    for key, v, e, t in zip(
        labels,
        *[data[k].mean((0, 1)) for k in ("values", "errors", "seconds")],
        strict=True,
    ):
        print(key, v[:, [1, 2, 13]].ravel().round(5), e[0].round(3), round(t, 4))
    memo.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel, int(os.environ.get("WORKERS", 5)))
