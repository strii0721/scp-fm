"""Individual integer cells with no coupling through output ranks or moments."""

import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_245 import out as parent
from src.cli.pop_fm.exp_245 import screens
from src.cli.pop_fm.exp_245 import src as data
from src.cli.pop_fm.score_178 import higher, score
from src.cli.scp_fm.exp_233 import load, locations, partition
from src.cli.scp_fm.panel_eval import aux, describe, jobs
from src.nn.pop_fm.beta.compact.cell_flow import CellFlow
from src.nn.pop_fm.beta.compact.independent import Distribution, draw_noise, quantile_table

out = parent.parent / "exp_250"
memo = {}
styles = [
    ("normal", False, False),
    ("normal_align", False, True),
    ("flow", True, False),
    ("flow_align", True, True),
]
arms = ["empirical", "joint", "joint_resample"] + [k for k, _, _ in styles]
keys = "sw cen mean var zero corr mean_r2 var_r2 props tail count depth local detected norm tail_norm skew kurt".split()


def metric(y, u, stats):
    t = describe(y, stats)
    return np.r_[
        score(t, u), aux(t, u), np.sqrt(((higher(t) - higher(u)) ** 2).mean(1))
    ]


def audit(d, noise, y, table, seed):
    n, g = y.shape
    other = draw_noise(n, g, seed + 1)
    for a, b in zip(noise, other, strict=True):
        b[:8] = a[:8]
    swap = np.random.default_rng(seed).permutation(n)
    repeat = np.repeat(np.arange(n // 2), 2)
    arrays = [(d.counts(other, table)[:8], y[:8])]
    for r in (swap, repeat, np.arange(16), np.arange(1)):
        arrays.append((d.counts(tuple(t[r] for t in noise), table), y[r]))
    result = np.array(
        [[np.count_nonzero(a != b), np.abs(a - b).sum()] for a, b in arrays]
    )
    assert not result[0].any(), result
    return result


def job(task):
    i, j = task
    m, net, stats, table = [memo[k] for k in ("m", "net", "stats", "table")]
    a = memo["x"][memo["ix"][i, j]]
    seed = 25010 + 4 * i + 2 * j
    z = m.coordinates(m.encode(a))
    u = describe(a, stats)
    take = np.random.default_rng(seed).integers(0, len(a), len(a))
    joint = m.decode(z, seed)
    values = [metric(y, u, stats) for y in (a[take], joint, joint[take])]
    noise = draw_noise(len(a), a.shape[1], seed)
    checks = []
    for _, flow, align in styles:
        d = Distribution.of(m, net, z, use_flow=flow, align=align)
        y = d.counts(noise, table)
        assert y.dtype == np.int32 and y.min() >= 0
        np.testing.assert_array_equal(
            y.sum(1), np.rint(np.exp(d.states(noise[0])[:, 0].clip(1.0, 15.0)))
        )
        values.append(metric(y, u, stats))
        if i < 3 and j == 0:
            checks.append(audit(d, noise, y, table, seed))
    return task, (values, checks)


def inputs(panel):
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    f = np.load(data / panel / "examples.npz")
    np.testing.assert_array_equal(f["groups"], idx)
    labels = f["labels"]
    use = np.unique(labels[f["tune"] & (labels >= 0)])
    select = np.stack([np.flatnonzero(labels == i)[:2] for i in use])
    ix = f["rows"][select] - len(bg)
    assert ix.min() >= 0 and ix.max() < len(x)
    m = load("m2816", 13700, panel)
    net = CellFlow.load(parent / panel / "conditional" / "flow.pt")
    np.testing.assert_array_equal(m.genes, genes)
    stats = dict(np.load(locations(13700, panel)["fit"] / "statistics.npz"))
    memo.update(
        x=x,
        ix=ix,
        m=m,
        net=net,
        stats=stats,
        table=quantile_table(m.field.codec.readout.table),
    )
    return idx[use]


def run(panel, workers):
    path = out / (panel + ".npz")
    if path.exists():
        return
    ids = inputs(panel)
    values = np.empty((len(ids), 2, len(arms), len(keys)))
    checks = {}
    with get_context("fork").Pool(workers) as pool:
        for key, (a, b) in jobs(pool, job, list(np.ndindex(len(ids), 2))):
            values[key] = a
            if b:
                checks[key] = b
    assert np.isfinite(values).all()
    a = np.asarray([checks[k] for k in sorted(checks)])
    np.savez(path, idx=ids, values=values, audit=a, arms=arms, keys=keys)
    print(panel, "checks", a.sum((0, 1)).tolist(), flush=True)
    print(values.mean((0, 1))[:, [0, 1, 2, 5, 11, 13, 16]].round(5), flush=True)
    memo.clear()


if __name__ == "__main__":
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    for panel in sys.argv[1:] or screens:
        run(panel, int(os.environ.get("WORKERS", 4)))
    print("all scored")
