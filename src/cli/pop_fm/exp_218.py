"""Independent evaluation of a small learned gate on measured and forecast codes."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_215 import codec
from src.cli.pop_fm.exp_216 import (
    bank,
    forecast,
    keys,
    load,
    panels,
    root,
    stress,
    summary,
)
from src.cli.pop_fm.exp_216 import out as previous
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.compact.gate import Gate, Gated, attach

fit = previous.parent / "exp_217"
out = previous.parent / "exp_218"
arms = ["pair", "adaptive_pair", "gate"]


def selected():
    key = json.loads((fit / "decision.json").read_text())["chosen"]
    return Gate.load(fit / (key + ".npz"))


def check(m, u, x, name, seed):
    z = m.coordinates(m.encode(x))
    np.testing.assert_array_equal(z, u.coordinates(u.encode(x)))
    y, src, pred = u.predict(x, name, seed)
    np.testing.assert_array_equal(z, src)
    context = m.prepare([name])
    np.testing.assert_array_equal(pred, m.transport(z, tuple(q[0] for q in context)))
    assert y.dtype.kind in "iu" and y.min() >= 0 and y.sum(1).min() > 0
    return np.asarray(
        [np.mean(y), np.mean(y == 0), np.mean(y.sum(1)), np.linalg.norm(pred)]
    )


def run(panel):
    prior = np.load(previous / panel / "inverse.npz")
    f = np.load(bank / panel / "validation.npz")
    src, truth, idx, names = f["source"], f["target"], f["idx"], f["names"]
    np.testing.assert_array_equal(names, prior["names"])
    x = partition(panel, "validation")[0]
    training = np.load(root / panel / "training.npz")["controls"]
    gate = selected()
    values = []
    tests = []
    checks = []
    for i, k in enumerate(keys):
        m = load(k, panel)
        u = attach(m, gate)
        base = m.field.codec.model.codec
        b = u.field.codec.model.codec
        checkrow = check(m, u, x[f["src"][0, 0]], names[0], 21800)
        checks.append(checkrow)
        n = len(m.genes)
        t = truth[..., :n]
        z = base.combine(t, truth[..., n : n + 1226])
        np.testing.assert_allclose(
            b.restore_mean(z[:4])[0, 1], b.restore_mean(z[0, 1]), atol=1e-6
        )
        v = forecast(m, src, names)
        # The gate is never given the truth for the forecast call.
        np.testing.assert_allclose(
            b.restore_mean(v[0, 0]),
            u.targets(
                m.transport(
                    m.coordinates(m.encode(x[f["src"][0, 0]])),
                    tuple(w[0] for w in m.prepare(names)),
                )
            )[0][:n],
            atol=5e-5,
        )
        y = np.stack([summary(b, t, z, idx), summary(b, t, v, idx)], axis=1)
        baseline = prior["values"][:, i][
            :, [list(prior["arms"]).index(name) for name in arms[:2]]
        ]
        values.append(np.concatenate([baseline, y[:, None]], axis=1))

        def reader(b, k):
            return Gated.of(b, gate) if k == "gate" else codec(b, k)

        q, design, cov = stress(base, training, arms, codec=reader)
        np.testing.assert_allclose(q[:2], prior["stress"][i, [0, 2]], atol=1e-7)
        np.testing.assert_array_equal(prior["design"], design)
        np.testing.assert_array_equal(prior["coverage"][i], cov)
        tests.append(q)
        print(panel, k, y.mean(0)[:, [0, 3]], flush=True)
    a = np.stack(values, 1)
    assert np.isfinite(a).all() and np.isfinite(tests).all()
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    np.savez(
        d / "inverse.npz",
        values=a,
        arms=arms,
        names=names,
        idx=idx,
        keys=keys,
        roles=prior["roles"],
        metrics=prior["metrics"],
        stress=tests,
        design=design,
        coverage=prior["coverage"],
        checks=checks,
    )


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        pool.map(run, ["H1", *panels])
