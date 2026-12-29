"""Separate mistakes inside and outside a measured mean subspace."""

import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_214 import keys
from src.cli.pop_fm.exp_216 import bank, forecast, load, panels
from src.nn.pop_fm.beta.compact.row_space import RowSpace, risk

out = bank.parent / "exp_219"
arms = [
    "identity",
    "control",
    "off",
    "specific",
    "shared",
    "center",
    "transport",
    "pair",
    "linear",
    "unclipped",
    "flow_unclipped",
]


def result(m, x, src, idx, names):
    b = m.field.codec.model.codec
    n = len(m.genes)
    model = RowSpace(b)
    assert model.rank == b.depth_index
    t = x[..., :n].astype(float)
    z = b.combine(t, x[..., n : n + 1226])
    v = forecast(m, src, names)
    h, d = m.prepare(names)

    def center(y):
        a = m.from_coordinates(y)
        q = np.zeros((len(y), b.width), np.float32)
        q[:, : b.depth_index] = a[:, : b.depth_index]
        return b.restore_mean(q)[:, None]

    common = center(m.field.mean[None] + np.zeros_like(d))
    shared = center(m.field.mean + d)
    proposed = center(m.field.mean + h + d)
    source = m.field.codec.model.baseline
    rows = []
    errors = []
    for i in range(0, len(idx), 6):
        cut = slice(i, i + 6)
        j = (np.arange(len(idx[cut])), slice(None), idx[cut])
        truth = t[cut]
        raw = z[cut]
        ctrl = source - truth
        off = ctrl.copy()
        off[j] = 0
        spec = common[cut] - truth
        spec[j] = 0
        sim = b.restore_mean(raw, clip=False)
        a = model.project(sim - truth)
        check = model.project(truth - truth.mean(1, keepdims=True))
        err = abs(check - model.project(check)).max()
        expected = b.combine(sim, raw[..., b.depth_index :])
        diff = abs(expected[..., : b.depth_index] - raw[..., : b.depth_index]).max()
        errors.append([err, diff, np.linalg.norm(a, axis=-1).max()])
        values = [
            np.zeros_like(ctrl),
            ctrl,
            off,
            spec,
            shared[cut] - truth,
            proposed[cut] - truth,
            b.restore_mean(v[cut]) - truth,
            b.restore_mean(raw) - truth,
            b.restore_mean(raw, correct=False) - truth,
            sim - truth,
            b.restore_mean(v[cut], clip=False) - truth,
        ]
        rows.append(np.stack([risk(model, y) for y in values], axis=1))
    test = np.max(errors, axis=0)
    assert test[0] < 1e-7 and test[1] < 1e-3 and test[2] < 1e-3
    return np.concatenate(rows), test, model.rank


def run(panel):
    dest = out / panel
    dest.mkdir(exist_ok=True, parents=True)
    f = np.load(bank / panel / "validation.npz")
    old = np.load(bank.parent / "exp_214" / panel / "error.npz")
    x, src, idx, names = f["target"], f["source"], f["idx"], f["names"]
    values = []
    tests = []
    ranks = []
    for i, k in enumerate(keys):
        m = load(k, panel)
        a, t, r = result(m, x, src, idx, names)
        for j, key in [(0, "pair"), (1, "linear"), (5, "control")]:
            np.testing.assert_allclose(
                a[:, arms.index(key), 0], old["values"][:, i, j, 0, 1:4], atol=1e-5
            )
        assert np.isfinite(a).all()
        print(panel, k, t, a.mean(0)[[3, 5, 6, 7], :, 1].round(4), flush=True)
        values.append(a)
        tests.append(t)
        ranks.append(r)
    np.savez(
        dest / "space.npz",
        values=np.stack(values, 1),
        names=names,
        keys=keys,
        arms=arms,
        idx=idx,
        columns=["all", "measured", "complement"],
        rank=ranks,
        checks=tests,
        metrics=["sse", "bias2", "variance"],
    )


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        pool.map(run, ["H1", *panels])
