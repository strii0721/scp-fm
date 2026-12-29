"""Evaluate mixed gene measurements with matched held-out innovations."""

import json
import os
import time
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_215 import measure, metrics
from src.cli.pop_fm.exp_216 import keys, load, panels, root, stress
from src.nn.pop_fm.beta.compact.mixed import Mixed, settings
from src.nn.pop_fm.beta.sparse.adaptive import response_axes

out = root.parent / "exp_228"
arms = ["pair", *settings]


def adapt(b, key):
    return b if key == "pair" else Mixed.make(b, key)


def density(b):
    v = np.zeros(len(b.avg))
    v[b.order[: b.exact]] = 1
    for lo, hi, w in b.sections:
        v[b.order[lo:hi]] = np.tile((w * w).sum(0), (hi - lo) // w.shape[1])
    return v


def run(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    tr = np.load(root / panel / "training.npz")
    x, ctrl = tr["full"][:, :5], tr["controls"]
    old = np.load(root.parent / "exp_215" / panel / "cv.npz")
    prev = np.load(root.parent / "exp_216" / panel / "inverse.npz")
    values = np.empty((len(x), len(keys), len(arms), 4, len(metrics)))
    elapsed = np.empty((len(keys), len(arms), 3))
    stress_rows = []
    for i, k in enumerate(keys):
        m = load(k, panel)
        b = m.field.codec.model.codec
        idx = m.field.codec.model.train["idx"]
        np.testing.assert_array_equal(idx, old["idx"])
        for fold in range(3):
            held = old["folds"] == fold
            extra = response_axes(b, b.avg, x[~held, 0, : len(b.avg)], idx[~held], 16)
            origin = replace(b, extra=extra)
            test = x[held, 1:]
            for j, arm in enumerate(arms):
                a = adapt(origin, arm)
                np.testing.assert_allclose(density(b), density(a), atol=1e-9)
                assert a.n_mean == b.n_mean
                if fold == 0:
                    for _, _, w in a.sections:
                        np.testing.assert_allclose(w @ w.T, np.eye(len(w)), atol=1e-9)
                tic = time.perf_counter()
                val = measure(a, test[..., : len(b.avg)], a.take(test), idx[held])
                elapsed[i, j, fold] = (time.perf_counter() - tic) / (4 * held.sum())
                values[held, i, j] = val
            print(
                panel, k, fold, values[held, i].mean((0, 2))[:, 0].round(3), flush=True
            )
        np.testing.assert_allclose(values[:, i, 0], old["values"][:, i, 0], atol=1e-5)
        s, plan, _ = stress(b, ctrl, arms, adapt, reencode=True)
        np.testing.assert_allclose(s[0], prev["stress"][i, 0], atol=1e-5)
        stress_rows.append(s)
        print(panel, k, "stress", np.sqrt(s[..., 0].mean((1, 2))).round(4), flush=True)
    assert np.isfinite(values).all() and np.max(values[..., 7]) < 0.005
    v = np.stack(stress_rows)
    np.savez(
        d / "cv.npz",
        idx=idx,
        keys=keys,
        arms=arms,
        values=values,
        metrics=metrics,
        stress=v,
        design=plan,
        timing=elapsed,
    )
    y = np.concatenate(
        (values.mean((0, 3))[..., [0, 3]], np.sqrt(v[..., 0].mean((2, 3)))[..., None]),
        axis=-1,
    )
    return y / y[:, :1]


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        values = np.stack(pool.map(run, ["H1", *panels]))
    avg = values.mean((0, 1))
    loss = avg @ np.array([0.4, 0.4, 0.2])
    chosen = arms[np.argmin(loss)]
    report = dict(arms=arms, summary=avg.tolist(), loss=loss.tolist(), chosen=chosen)
    (out / "decision.json").write_text(json.dumps(report, indent=2))
    print(report)
