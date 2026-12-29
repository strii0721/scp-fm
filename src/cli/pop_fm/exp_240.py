"""Separate covariance completion, count realization and held-out score errors."""

import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_203 import pair, state
from src.cli.pop_fm.exp_239 import (
    fields,
    fit,
    load,
    locations,
    screens,
    train_seeds,
)
from src.cli.pop_fm.exp_239 import out as parent
from src.cli.pop_fm.score_178 import score
from src.cli.scp_fm.exp_202 import out as reference
from src.cli.scp_fm.panel_eval import aux, describe, draw_seed, jobs, seeds
from src.cli.scp_fm.screens import partition
from src.evaluation.pop_fm.transfer import moments, projected
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.scp_fm.dispersion import AlignedFlow, replace_tail

out = parent.parent / "exp_240"
arms = ["m2816", "aligned", "negative", "revealed"]


def features(y):
    v = describe(y, state["stats"])
    k = state["m"].codec.basis
    x = k.projected(pad(y)).astype(float)
    c = np.cov(x.T, ddof=0)
    t = fields(np.pad(c, ((1, 0), (1, 0))))
    r = {"cov": t[0], "rho": t[1]}
    for key in ["corr", "local", "props", "detected"]:
        r[key] = v[key].ravel()
    for label, u in [
        ("top", v["proj"][:, :7]),
        ("mid", v["proj"][:, 7:24]),
        ("end", v["proj"][:, 24:]),
    ]:
        r.update(projected(u, label))
    return r, v


def fields_of_basis(c):
    return fields(np.roll(c, (1, 1), axis=(0, 1)))


def one(task):
    i, seed = task
    draw = draw_seed(i, seed, 0)
    a, b = pair(i, seed)
    m = state["m"]
    basis = m.codec.basis
    z = m.coordinates(m.encode(a))
    full, h, _ = m.targets(z)
    ref = basis.moments(basis.encode(pad(a)))[1]
    r = m.codec.reader(h, draw, 128)
    marginal = r.marginal(full)
    rows, info = map(list, zip(features(a), features(b), strict=True))
    outputs = []
    min_eig = []
    for k in arms:
        if k == arms[-1]:
            f = replace_tail(basis, full, ref)
        else:
            f, u, _ = state[k].targets(z)
            np.testing.assert_array_equal(u, h)
        np.testing.assert_array_equal(f[: basis.width], full[: basis.width])
        c = basis.moments(f)[1]
        min_eig.append(np.linalg.eigvalsh(c).min())
        y = r.shape(marginal, f)
        y = adjust(y, basis.axes, m.chart.profile, m.profile_at(z), draw, 0.1, 1)[0]
        if task == state["anchor"] and k != arms[-1]:
            np.testing.assert_array_equal(state[k].decode(z, draw), y)
        w, desc = features(y)
        fields0 = fields_of_basis(c)
        w["target_cov"], w["target_rho"] = fields0
        rows.append(w)
        outputs.append([np.r_[score(desc, truth), aux(desc, truth)] for truth in info])
    for a in rows[:2]:
        for k in ("cov", "rho"):
            a["target_" + k] = a[k]
    return i, ({k: np.stack([v[k] for v in rows]) for k in rows[-1]}, outputs, min_eig)


def run(panel):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    seed = train_seeds[0]
    path = locations(seed, panel)["fit"]
    m = load("m2816", seed, panel)
    with np.load(path / "training.npz") as tr:
        op = fit(m, tr)
    a = AlignedFlow.wrap(m, op)
    a.save(d / "aligned")
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    np.testing.assert_array_equal(genes, m.genes)
    use = np.flatnonzero(sizes >= 256)
    state.update(
        m=m,
        m2816=m,
        aligned=AlignedFlow.load(d / "aligned"),
        negative=AlignedFlow.wrap(m, op, negative=True),
        stats=dict(np.load(path / "statistics.npz")),
        x=x,
        starts=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
        anchor=(use[0], seeds[0]),
    )
    u = x[:128]
    np.testing.assert_array_equal(
        state["aligned"].predict(u, genes[idx[0]])[0], a.predict(u, genes[idx[0]])[0]
    )
    v = []
    s = []
    e = []
    with get_context("fork").Pool(int(os.getenv("WORKERS", 4))) as pool:
        for r in seeds:
            data = dict(jobs(pool, one, [(i, r) for i in use]))
            keys = list(data[use[0]][0])
            v.append(
                np.stack(
                    [moments(np.stack([data[i][0][key] for i in use])) for key in keys],
                    -2,
                )
            )
            s.append(np.stack([data[i][1] for i in use]))
            e.append(np.stack([data[i][2] for i in use]))
            print(panel, r, np.min(e))
    s = np.stack(s)
    v = np.stack(v)
    assert np.isfinite(v).all() and np.min(e) > -2e-4
    earlier = np.load(reference / panel / "readout.npz")
    np.testing.assert_array_equal(genes[idx[use]], earlier["names"])
    np.testing.assert_allclose(
        s[:, :, 0],
        earlier["values"][:, :, list(earlier["arms"]).index("m2816"), :, : s.shape[-1]],
        atol=1e-7,
    )
    print(panel, keys, np.round(v.mean((0, 1))[1, :, :2] / v.mean((0, 1))[0, :, :2], 4))
    np.savez(
        d / "transfer.npz",
        values=v,
        keys=keys,
        arms=arms,
        scores=s,
        eig=e,
        names=genes[idx[use]],
        seeds=seeds,
    )
    state.clear()


if __name__ == "__main__":
    for panel in screens:
        run(panel)
