"""Separate repeatability, transfer and integer readout with known endpoint substitutions."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.score_096 import (
    measure,
    metrics,
    score,
    seeds,
    setup,
    state,
)
from src.cli.pop_fm.score_096 import out as prep
from src.nn.scp_fm.phi import Phi

out = prep.parent / "exp_130"
arms = [
    "pred",
    "no_shape_noise",
    "true_cov",
    "true_hist",
    "true_shape",
    "true_location",
    "swapped",
    "true",
]
memo = {}


def trial(i, seed, r):
    return np.random.default_rng([12601, i, 128, seed, r]).choice(
        state["targets"][memo["names"][i]], (2, 128), replace=False
    )


def one(task):
    i, seed, r = task
    m = memo["m"]
    a, b = state["ref"][trial(i, seed, r)]
    alt = state["ref"][trial(memo["permutation"][i], seed, r)[0]]
    s = state["stats"]
    ta, tb = measure(a, s), measure(b, s)
    za, zb, other = [m.coordinates(m.encode(x)) for x in (a, b, alt)]
    loc = m.chart.j + 1
    hist = m.chart.main
    shape = slice(loc, None)
    cov = slice(loc, hist)
    bins = slice(hist, None)
    rng = np.random.default_rng([13001, i, seed, r])
    source = state["c"][rng.choice(state["ntc"][memo["role"]], 128, replace=True)]
    z = m.coordinates(m.encode(source))
    c, d = memo["context"]
    y = m.transport(z, (c[i], d[i]))
    drift = (m.mean + c[i] + d[i]).astype("f")

    def replace(x, w, k):
        v = x.copy()
        v[k] = w[k]
        return v

    codes = [
        y,
        replace(y, drift, shape),
        replace(y, za, cov),
        replace(y, za, bins),
        replace(y, za, shape),
        replace(za, y, shape),
        replace(za, other, shape),
        za,
    ]
    values = []
    restored = []
    for code in codes:
        counts = m.decode(code, seed=int(rng_seed(i, seed, r)))
        v = measure(counts, s)
        values.append([score(v, ta), score(v, tb)])
        restored.append(m.coordinates(m.encode(counts)))
    return (
        i,
        seeds.index(seed) * 2 + r,
        values,
        np.stack([za, zb, drift, z, *codes, *restored]),
        score(ta, tb),
    )


def rng_seed(i, seed, r):
    return np.random.SeedSequence([13002, i, seed, r]).generate_state(1)[0]


def report(x, m, names):
    loc = m.chart.j
    hist = m.chart.main
    blocks = [
        slice(0, m.chart.start),
        slice(m.chart.start, loc),
        slice(loc, loc + 1),
        slice(loc + 1, hist),
        slice(hist, None),
    ]
    weights = {}
    # x is (round, target, arm, coordinate). Center targets inside a round.
    for name, q in zip(
        ["residual", "location", "depth", "covariance", "histogram"],
        blocks,
        strict=True,
    ):
        h = x[..., q].astype(float)
        h -= h.mean(1, keepdims=True)
        a, b = h[:, :, 0], h[:, :, 1]

        def inner(v, w):
            return float(np.mean(np.sum(v * w, -1)))

        self = 0.5 * (inner(a, a) + inner(b, b))
        cross = inner(a, b)
        z = {"single": self, "cross": cross, "repeat": cross / self}
        for k, t in enumerate(names[2:], 2):
            u = h[:, :, k]
            # Relate all vectors to the independent B batch. A is the reconstruction source.
            raw = inner(u, b)
            mag = inner(u, u)
            est = u.mean(0, keepdims=True)
            noise = inner(u - est, u - est)
            z[t] = [
                raw / cross if cross > 0 else None,
                np.sqrt(mag / self),
                raw / np.sqrt(max(1e-20, self * mag)),
                noise / self,
            ]
        weights[name] = z
    return weights


def run(role, dest, workers):
    setup(role)
    m = Phi.load(prep.parent / "exp_128/root_fixed")
    names = [k for k, v in state["targets"].items() if len(v) >= 256]
    perm = np.random.default_rng(13003).permutation(len(names))
    idx = np.empty_like(perm)
    idx[perm] = np.roll(perm, 1)
    memo.update(m=m, context=m.prepare(names), names=names, permutation=idx, role=role)
    dest.mkdir(parents=True, exist_ok=True)
    tasks = [(i, s, r) for r in [0, 1] for s in seeds for i in range(len(names))]
    entries = ["a", "b", "drift", "source", *arms, *["read_" + a for a in arms]]
    values = np.empty((6, len(names), len(arms), 2, len(metrics)))
    bins = np.empty((6, len(names), len(entries), m.width), dtype="f")
    real = np.empty((6, len(names), len(metrics)))
    with get_context("fork").Pool(workers) as pool:
        for count, (i, j, v, h, e) in enumerate(pool.imap_unordered(one, tasks), 1):
            values[j, i] = v
            bins[j, i] = h
            real[j, i] = e
            if count % 32 == 0:
                print("generated", count, len(tasks))
    np.savez(
        dest / "audit.npz",
        trials=values,
        arms=arms,
        entries=entries,
        states=bins,
        real=real,
        names=names,
        permutation=idx,
        metrics=metrics,
    )
    tab = report(bins, m, entries)
    for name, u in tab.items():
        print(name, "repeat", u["repeat"], "drift", u["drift"], "read", u["read_true"])
    for name, v in zip(arms, values.mean((0, 1)), strict=True):
        print(name, v[:, [0, 1, 2, 5, 8, 9, 11]].round(6))
    (dest / "summary.json").write_text(json.dumps(tab, indent=2))


if __name__ == "__main__":
    run("validation", out, int(os.getenv("WORKERS", "10")))
