"""Separate the nonlinear map from per-block units and test small empirical samples."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_126 import concordance, distances, flow
from src.cli.pop_fm.score_096 import out as prep
from src.cli.pop_fm.score_096 import seeds, setup, state
from src.nn.pop_fm.beta.coordinates import StateChart, probabilities
from src.nn.scp_fm.upsilon import Upsilon

out = prep.parent / "exp_127"
families = ["log", "root"]
methods = ["equal", "fixed", "reliable"]
spec = {}


def training(m):
    base = np.load(prep / "base.npz")
    train = np.load(prep / "train.npz")
    h = np.load(prep.parent / "exp_116/training.npz")
    b = m.model.codec

    def code(z, h):
        return np.concatenate([m.model.cross.take(b.take(z)), h], axis=-1)

    raw = train["z"]
    x = code(raw[..., 1:, :], h["targets"])
    a = code(base["z"], h["controls"])
    return a, x


def initialize():
    m = Upsilon.load(prep.parent / "exp_124/5860")
    c, t = training(m)
    tables = {}
    op = {}
    weights = {}
    for kind in families:
        chart = StateChart.of(m, kind == "root")
        v = chart.transform(c)
        u = chart.transform(t)
        op[kind] = chart
        for label in methods:
            key = f"{kind}_{label}"
            tables[key], weights[key] = chart.calibrate(v, u, label)
    spec.update(
        m=m,
        charts=op,
        scales=tables,
        labels=["raw", "velocity", *tables],
        weights=weights,
    )


def representations(z):
    raw = {"raw": z, "velocity": flow(z, spec["m"])}
    for k, m in spec["charts"].items():
        v = m.transform(z)
        for method in methods:
            name = f"{k}_{method}"
            raw[name] = v * spec["scales"][name]
    return raw


def stability(i):
    rng = np.random.default_rng([12611, i])
    if i < 6:
        ref = state["c"][rng.choice(state["ntc"]["train"], 128, replace=False)]
    else:
        ids = list(state["targets"].values())[i - 6]
        ref = state["ref"][rng.choice(ids, min(len(ids), 128), replace=False)]
    m = spec["m"]
    z = m.encode(ref)
    vec = np.stack([m.encode(x[None]) for x in ref]).astype(float)
    total = representations(z)
    rows = []
    for n in [8, 16, 32, 64, 128, 256, 512]:
        trial = rng.multinomial(n, np.ones(len(ref)) / len(ref), size=96) @ vec / n
        values = representations(trial)
        group = []
        for k, t in values.items():
            mse = np.mean(np.sum((t - total[k]) ** 2, axis=-1))
            var = np.var(t, axis=0, ddof=1).sum()
            bias = np.sum((t.mean(0) - total[k]) ** 2) - var / len(t)
            group.append([mse, var, bias])
        rows.append(group)
    return rows


def inspect(z):
    check = []
    for name in families:
        m = spec["charts"][name]
        u = m.transform(z)
        delta = abs(z - m.restore(u))
        record = [delta.max(), np.mean(np.linalg.norm(delta, axis=-1))]
        minimum = 1e8
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            v = m.restore((1.0 - t) * u[0] + t * u[1])
            S = m.cross.matrix(v[:, : m.main])
            minimum = min(minimum, np.linalg.eigvalsh(S).min())
            p = probabilities(v[:, m.main :])
            np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-8)
            assert p.min() >= 0 and minimum >= -1e-6
        check.append([*record, minimum])
    return check


def job(task):
    n, seed, r = task
    names = [k for k, v in state["targets"].items() if len(v) >= 2 * n]
    draws = [
        np.random.default_rng([12601, i, n, seed, r]).choice(
            state["targets"][k], size=(2, n), replace=False
        )
        for i, k in enumerate(names)
    ]
    m = spec["m"]
    z = np.stack([[m.encode(state["ref"][pair[j]]) for pair in draws] for j in [0, 1]])
    obs = representations(z)
    table = spec[n]
    assert list(table["names"]) == names
    index = 2 * seeds.index(seed) + r
    r0, r1 = table["real"][index]
    truth = np.arange(len(names))
    labels = spec["labels"]
    D = np.stack([cdist(*obs[k]) for k in labels])
    hit = 0.5 * ((D.argmin(1) == truth).astype(float) + (D.argmin(2) == truth))
    for k in ["raw", "velocity"]:
        np.testing.assert_array_equal(
            hit[labels.index(k)],
            table["hits"][index, list(table["arms"]).index("5860_" + k)],
        )
    a, b = [np.stack([distances(obs[k][j]) for k in labels]) for j in [0, 1]]
    same = 0.5 * (concordance(a, r0) + concordance(b, r1))
    other = 0.5 * (concordance(a, r1) + concordance(b, r0))
    return n, index, hit, same, other, inspect(z)


def run(role, dest, geometry, workers=8):
    dest.mkdir(exist_ok=True, parents=True)
    initialize()
    setup(role)
    for n in [32, 128]:
        spec[n] = dict(np.load(geometry / f"n{n}.npz"))
    tasks = [(n, seed, r) for n in [32, 128] for seed in seeds for r in range(2)]
    labels = spec["labels"]
    print("training weights", spec["weights"])
    np.savez(dest / "scales.npz", **spec["scales"])
    report = {"weights": spec["weights"]}
    with get_context("fork").Pool(workers) as pool:
        t = np.array(pool.map(stability, range(18)))
        np.savez(dest / "stability.npz", arms=labels, trials=t)
        for i, k in enumerate(labels):
            y = t[:, :, i].mean(0)
            print(
                k,
                "relative MSE",
                np.round(y[:, 0] / y[4, 0], 3),
                "bias at 128",
                round(y[4, 2] / y[4, 0], 4),
            )
        results = {}
        for n, index, *row in pool.imap_unordered(job, tasks):
            results.setdefault(n, {})[index] = row
            if len(results[n]) == 6:
                v = [results[n][i] for i in range(6)]
                hits, same, other, checks = [np.stack(a) for a in zip(*v, strict=True)]
                np.savez(
                    dest / f"n{n}.npz",
                    names=spec[n]["names"],
                    arms=labels,
                    hits=hits,
                    same=same,
                    independent=other,
                    checks=checks,
                )
                report[n] = {}
                for j, k in enumerate(labels):
                    a = np.r_[
                        hits[:, j].mean(),
                        same[:, j].mean((0, -1)),
                        other[:, j].mean((0, -1)),
                    ]
                    report[n][k] = a.tolist()
                    print(n, k, a.round(5))
                print(
                    "roundtrip",
                    checks[..., 0].max(0),
                    "positive",
                    checks[..., 2].min(0),
                )
    (dest / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run("validation", out, prep.parent / "exp_126", int(os.getenv("WORKERS", "8")))
