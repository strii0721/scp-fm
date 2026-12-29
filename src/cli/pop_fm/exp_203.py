"""Cross-replicate shape transfer when the entire location code is fixed."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_195 import load, panels, partition, root
from src.cli.scp_fm.exp_195 import out as original
from src.cli.scp_fm.panel_eval import describe, draw_seed, jobs, seeds, shuffled
from src.evaluation.pop_fm.transfer import moments, projected, residual_axes, variants
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad

out = root.parent / "exp_203"
state = {}


def describe_all(y):
    s = state["stats"]
    f = describe(y, s)
    a = expression(pad(y)) - s["mean"]
    p = a @ s["components"].T
    r = a @ state["residual"]
    result = {
        k: f[k].ravel()
        for k in ["mean", "zero", "var", "corr", "props", "local", "detected"]
    }
    result["depth"] = np.sort(f["depth"]) - f["depth"].mean()
    for v, name in [
        (p[:, :7], "top"),
        (p[:, 7:24], "mid"),
        (p[:, 24:], "end"),
        (r, "outside"),
    ]:
        result.update(projected(v, name))
    return {k: a.astype("f") for k, a in result.items()}


def pair(i, seed):
    ids = np.random.default_rng([12601, i, 128, seed, 0]).choice(
        state["sizes"][i], (2, 128), replace=False
    )
    return state["x"][state["starts"][i] + ids]


def one(task):
    i, seed = task
    m = state["m"]
    a, b = pair(i, seed)
    y = m.coordinates(m.encode(a))
    donor = m.coordinates(m.encode(pair(state["other"][i], seed)[0]))
    rows = [describe_all(a), describe_all(b)]
    draw = draw_seed(i, seed, 0)
    g = len(m.genes)
    bg = m.targets(y)[0][:g]
    for key, r in variants(m, y, donor).items():
        np.testing.assert_array_equal(bg, m.targets(r)[0][:g])
        z = m.decode(r, draw)
        rows.append(describe_all(z))
    return i, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    m = load("top16", original / panel)
    b = m.field.codec.model.codec
    stats = dict(np.load(root / panel / "statistics.npz"))
    control, _, _, _, genes = partition(panel, "train", False)
    ids = np.random.default_rng(20300).choice(len(control), 2048, replace=False)
    r = residual_axes(
        expression(pad(control[ids])), np.column_stack([b.basis.axes, b.extra])
    )
    np.save(d / "residual.npy", r)
    _, x, idx, sizes, g = partition(panel, "validation", True)
    np.testing.assert_array_equal(g, genes)
    np.testing.assert_array_equal(g, m.genes)
    valid = np.flatnonzero(sizes >= 256)
    other = dict(zip(valid, valid[shuffled(len(valid))], strict=True))
    state.update(
        x=x,
        m=m,
        stats=stats,
        residual=r.astype("f"),
        sizes=sizes,
        starts=np.r_[0, np.cumsum(sizes)],
        other=other,
    )
    names = genes[idx[valid]]
    arms = list(variants(m, m.field.mean, m.field.mean))
    result = []
    with get_context("fork").Pool(workers) as pool:
        for seed in seeds:
            table = dict(jobs(pool, one, [(i, seed) for i in valid]))
            keys = list(table[valid[0]])
            data = np.stack(
                [moments(np.stack([table[i][k] for i in valid])) for k in keys], axis=2
            )
            del table
            print(panel, seed, data.shape)
            result.append(data)
    v = np.stack(result)
    assert np.isfinite(v).all()
    np.testing.assert_allclose(
        v[:, :, :, :, 2:6], np.repeat(v[:, :, :1, :, 2:6], len(arms), axis=2)
    )
    f = np.load(original / panel / "readout.npz")
    np.testing.assert_array_equal(names, f["names"])
    reference = f["values"][:, :, list(f["arms"]).index("top16")]
    for k, j in [("mean", 2), ("detected", 13), ("local", 12)]:
        value = v[:, :, arms.index("full"), keys.index(k), :2]
        dim = {"mean": len(genes), "detected": 1, "local": 1100}[k]
        np.testing.assert_allclose(
            np.sqrt(value * dim), reference[:, :, :, j], rtol=1e-4, atol=1e-7
        )
    np.savez(
        d / "transfer.npz",
        values=v,
        names=names,
        arms=arms,
        keys=keys,
        seeds=seeds,
        other=[other[i] for i in valid],
    )
    u = v.mean((0, 1))
    print(panel, "verified", np.round(u[2, :, :2] / u[0, :, :2], 3))
    state.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", 4)))
