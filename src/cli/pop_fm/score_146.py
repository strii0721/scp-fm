"""Cross control populations with independent generation seeds. Preserve interactions."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_146 import out
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import seeds
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.panel_eval import (
    describe,
    draw_seed,
    env,
    jobs,
    source_rows,
    target_rows,
)
from src.cli.scp_fm.screens import partition
from src.nn.scp_fm.comparisons import GlobalFlow
from src.nn.scp_fm.psi import AllocatedFlow

metrics = ["projected", "centered", "depth", "proportions", "local_gram", "mean"]
arms = ["psi", "marginal", "no_shape", "wave"]


def properties(x):
    a = describe(x, env["stats"])
    return (
        a["proj"],
        a["proj"] - a["proj"].mean(0),
        np.sort(a["depth"]),
        a["props"],
        a["local"],
        a["mean"],
    )


def norm2(x):
    return np.sum(x * x)


def parts(a, b, c, d):
    # Rows change the source population. Columns change readout randomness.
    interaction = norm2(a - b - c + d) / 4
    source = norm2(a + b - c - d) / 8 - interaction / 2
    noise = norm2(a - b + c - d) / 8 - interaction / 2
    total = (norm2(a - d) + norm2(b - c)) / 4
    np.testing.assert_allclose(
        source + noise + interaction, total, atol=1.0e-7, rtol=1.0e-6
    )
    return [source, noise, interaction, total]


def job(task):
    i, seed = task
    p = env["psi"]
    w = env["wave"]
    data = {k: [] for k in arms}
    for r in range(2):
        x = env["control"][source_rows(i, seed, r)]
        c, d = env["ctx"]
        ctx = (c[i], d[i])
        z = p.coordinates(p.encode(x))
        y = p.transport(z, ctx)
        v = y.copy()
        j = p.chart.j + 1
        v[j:] = (p.field.mean + c[i] + d[i])[j:]
        full, h = p.lift(y)
        u = w.transport(w.coordinates(w.encode(x)), tuple(a[i] for a in env["wctx"]))
        for s in range(2):
            draw = draw_seed(i, seed, s)
            reader = p.codec.reader(h, draw)
            marginal = reader.marginal(full)
            data["marginal"].append(properties(marginal))
            data["psi"].append(properties(reader.shape(marginal, full, 4)))
            data["no_shape"].append(properties(p.decode(v, draw)))
            data["wave"].append(properties(w.decode(u, draw)))
    ref = [properties(env["cells"][target_rows(i, seed, r)]) for r in range(2)]
    truth = [norm2(a - b) / 2 for a, b in zip(*ref, strict=True)]
    summary = np.stack(
        [[parts(*vals) for vals in zip(*data[k], strict=True)] for k in arms]
    )
    return task, np.array(truth), summary


def run(panel, role, dest, workers):
    dest.mkdir(exist_ok=True, parents=True)
    bg, x, idx, sizes, genes = partition(panel, role, True)
    p = AllocatedFlow.load(previous / panel / "psi")
    w = GlobalFlow.load(previous / panel / "wave", p)
    env.clear()
    env.update(
        control=bg,
        cells=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes, dtype=np.int64)],
        ntrain=len(partition(panel, "train")[0]),
        stats=dict(np.load(root / panel / "statistics.npz")),
        psi=p,
        wave=w,
        ctx=p.prepare(genes[idx]),
        wctx=w.prepare(genes[idx]),
    )
    tasks = [(i, seed) for seed in seeds for i in range(len(idx))]
    rows = {}
    print(panel, "variance")
    with get_context("fork").Pool(workers) as pool:
        for task, t, s in jobs(pool, job, tasks):
            rows[task] = t, s
    truth, v = [
        np.stack(a).reshape((3, len(idx)) + a[0].shape)
        for a in zip(*(rows[t] for t in tasks), strict=True)
    ]
    np.savez(
        dest / "components.npz",
        truth=truth,
        values=v,
        metrics=metrics,
        arms=arms,
        names=genes[idx],
        parts=["source", "decoder", "interaction", "total"],
    )
    ratios = v.mean((0, 1)) / truth.mean((0, 1))[:, None]
    for k, r in zip(arms, ratios, strict=True):
        print(k, r.round(5))
    env.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or [*panels, "H1"]:
        run(panel, "validation", out / panel, int(os.getenv("WORKERS", "8")))
