"""Paired, equally sampled distribution tests on H1. Prediction sees no response."""

import json
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.h1 import g
from src.cli.pop_fm.h1 import out as prep
from src.cli.pop_fm.score_096 import measure, metrics, score, seeds, setup, state
from src.cli.scp_fm.exp_100 import out
from src.nn.scp_fm.nu import Predictor

labels = [
    "control",
    "average",
    "direct",
    "conditional_mean",
    "translation",
    "blind",
    "control_features",
    "flow",
    "no_shape",
    "projected",
]
additional = [
    "within",
    "real_within",
    "energy",
    "centered_energy",
    "latent_spread",
    "real_latent_spread",
    "target_abs",
    "other_l2",
    "other_cos",
    "other_centered_cos",
    "other_sse",
    "other_signal",
]
env = {}


def evaluate(i, t, seed, r):
    p = env["predictor"]
    f = p.flow
    b = p.codec
    j = env["idx"][i]
    rng = np.random.default_rng([10013, i, seed, r])
    source = state["c"][rng.choice(state["ntc"][env["role"]], 128, replace=True)]
    init = state["c"][rng.choice(state["ntc"]["train"], 128, replace=False)]
    start = time.perf_counter()
    x = b.encode(source)
    tm = time.perf_counter()
    z = f.predict(x, env["delta"][i])
    tf = time.perf_counter()
    decoder = b.decoder(init, seed)
    td = time.perf_counter()
    u = env["delta"][i]
    entries = {
        "average": f.predict(x, None, "mean"),
        "direct": f.predict(x, None, "mean"),
        "conditional_mean": f.predict(x, u, "mean"),
        "translation": f.predict(x, u, "translation"),
        "blind": f.predict(x),
        "control_features": f.predict(x, env["control"][i]),
        "flow": z,
        "projected": f.predict(x, u, "projected"),
    }
    if "extend" in env:
        entries.update(env["extend"](i, seed, x))
    populations = env["populations"](i, seed, source) if "populations" in env else {}
    # Common auxiliary distance only. Generation consumes the actual candidate's lift.
    entries.update({k: b.take(full) for k, full in populations.items()})
    outputs = {"control": source}
    if "thin" in env["arms"]:
        thin = source.copy()
        thin[:, j] = np.random.default_rng([10601, i, seed, r]).binomial(
            source[:, j], f.direct
        )
        outputs["thin"] = thin
    if any(k.startswith("innovation_") for k in env["arms"]):
        from src.nn.pop_fm.delta import residual as omicron

        sidecar = omicron.encode(source, b.lift(x))
    anonymous = env["anonymous"](i, seed, r) if "anonymous" in env else None
    timing = None
    diagnostics = {}
    for k, endpoint in entries.items():
        if k not in env["arms"] and not (k == "flow" and "no_shape" in env["arms"]):
            continue
        now = time.perf_counter()
        zfull = (
            populations[k]
            if k in populations
            else b.lift(
                endpoint, None if k in ("average", "common") else p.target_prior(j)
            )
        )
        q, cov = b.basis.moments(zfull)
        neg = np.linalg.eigvalsh(cov)
        diagnostics[k] = [
            np.sum(neg < -1e-7),
            np.maximum(-neg, 0).sum() / np.abs(neg).sum().clip(1e-10),
        ]
        if k.startswith("innovation_"):
            outputs[k] = omicron.decode(sidecar, zfull, seed=seed)
            continue
        readout = anonymous if k.startswith("rho_") else decoder
        if k.startswith("tau_"):
            readout = env["conditioned"](k, i, seed, r)
        pre = readout.marginal(zfull)
        count, options = env.get("readout_options", {}).get(k, (2, {}))
        y = readout.shape(pre, zfull, count, **options)
        if k == "flow":
            timing = [tm - start, tf - tm, td - tf + time.perf_counter() - now]
            outputs["no_shape"] = pre
        outputs[k] = y
        if k + "_no_shape" in env["arms"]:
            outputs[k + "_no_shape"] = pre
            diagnostics[k + "_no_shape"] = diagnostics[k]
    labels = env["arms"]
    entries.update(control=x, no_shape=z)
    if "thin" in outputs:
        entries["thin"] = b.encode(outputs["thin"])
    entries.update(
        {k + "_no_shape": v for k, v in entries.items() if k + "_no_shape" in labels}
    )
    # Do not read target cells or their summaries until all predictions are complete.
    ref = state["ref"][rng.choice(state["targets"][t], 128, replace=True)]
    a = measure(ref, state["stats"])
    v = {k: measure(outputs[k], state["stats"]) for k in labels}
    x1 = b.encode(ref)

    def scaled(h):
        return f.coordinates(h).astype("f")

    details = np.stack(
        [
            diagnostics.get(k, diagnostics["flow"] if k == "no_shape" else [0.0, 0.0])
            for k in labels
        ]
    )
    if "extras" in env:

        def norm(x):
            return (x - x.mean(0)) / x.std(0).clip(1e-8)

        def detected(x):
            return np.sort((x > 0).mean(1))

        t = norm(a["proj"])
        counts = detected(ref)
        diag = []
        for k in labels:
            u = norm(v[k]["proj"])
            diag.append(
                [
                    rms(detected(outputs[k]) - counts),
                    rms(u - t),
                    abs((abs(u) > 2.5).mean() - (abs(t) > 2.5).mean()),
                ]
            )
        details = np.column_stack((details, diag))
    return a, v, scaled(x1), {k: scaled(entries[k]) for k in labels}, timing, details


def rms(x):
    return np.sqrt(np.mean(x * x))


def cosine(a, b):
    return a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-10)


def job(arg):
    i, t, seed, rep = arg
    arms = env["arms"]
    vals = [evaluate(i, t, seed, 2 * rep + r) for r in range(2)]
    y0, s0, z0, h0, *_ = vals[0]
    y1, s1, z1, h1, *_ = vals[1]
    rows = []
    for k in arms:
        m0 = score(s0[k], y0)
        m1 = score(s1[k], y1)

        def width(a, b):
            delta = a["proj"] - b["proj"]
            return np.array([rms(delta), rms(delta - delta.mean(0))])

        pred = width(s0[k], s1[k])
        real = width(y0, y1)
        energy = m0[:2] + m1[:2] - pred - real
        rows.append(
            np.r_[
                (m0 + m1) / 2,
                pred[0],
                real[0],
                energy,
                np.linalg.norm(h0[k] - h1[k]),
                np.linalg.norm(z0 - z1),
            ]
        )
    means = np.stack([(s0[k]["mean"] + s1[k]["mean"]) / 2 for k in arms])
    return (
        i,
        seed,
        rep,
        np.stack(rows),
        means,
        np.mean([v[-2] for v in vals], 0),
        np.mean([v[-1] for v in vals], 0),
    )


def start(role="validation", arms=labels):
    setup(role)
    p = Predictor.load(out)
    names = sorted(state["targets"])
    ix, d = p.conditions(names)
    _, co = p.conditions(names, "control")
    env.update(
        predictor=p, role=role, arms=arms, idx=ix, delta=d, control=co, names=names
    )


def response(avg, truth):
    p = env["predictor"]
    base = p.baseline
    steady = p.codec.restore_mean(p.flow.raw(p.flow.mean))
    tab = []
    for i, a in enumerate(avg):
        j = env["idx"][i]
        mask = np.arange(g) != j
        actual = truth[i]
        delta = actual[mask] - base[mask]
        centered = actual[mask] - steady[mask]
        current = []
        for t in a:
            residual = t[mask] - actual[mask]
            current.append(
                [
                    abs(t[j] - actual[j]),
                    np.linalg.norm(residual),
                    cosine(t[mask] - base[mask], delta),
                    cosine(t[mask] - steady[mask], centered),
                    residual @ residual,
                    np.linalg.norm(t[mask] - steady[mask]),
                ]
            )
        tab.append(current)
    return np.array(tab)


def score_all(dest, repetitions=1, workers=14):
    dest.mkdir(exist_ok=True, parents=True)
    names = env["names"]
    arms = env["arms"]
    jobs = [
        (i, t, seed, r)
        for r in range(repetitions)
        for seed in seeds
        for i, t in enumerate(names)
    ]
    vals = np.zeros((len(names), 3, repetitions, len(arms), len(metrics) + 6))
    avg = np.zeros((len(names), len(arms), g), np.float64)
    diag = np.zeros((len(names), len(arms), 2 + len(env.get("extras", []))))
    times = []
    with get_context("fork").Pool(workers) as pool:
        for count, (i, seed, r, row, means, latency, d) in enumerate(
            pool.imap_unordered(job, jobs), 1
        ):
            vals[i, seeds.index(seed), r] = row
            avg[i] += means
            diag[i] += d
            times.append(latency)
            if count % 25 == 0:
                print("predicted", count, len(jobs))
    avg /= 3 * repetitions
    diag /= 3 * repetitions
    if env["role"] == "validation" and not env.get("recompute", False):
        v = np.load(prep / "validation.npz")
        assert list(v["names"]) == names
        truth = v["z"][:, 0, :g]
    else:
        from src.nn.pop_fm.beta.template import expression
        from src.nn.pop_fm.beta.full_panel import pad

        truth = []
        for t in names:
            ids = state["targets"][t]
            m = np.zeros(g)
            for ix in np.array_split(ids, 1 + len(ids) // 256):
                m += expression(pad(state["ref"][ix])).sum(0, dtype=float)
            truth.append(m / len(ids))
        truth = np.array(truth)
    cols = metrics + additional
    res = response(avg, truth)
    scores = np.concatenate((vals.mean((1, 2)), res), axis=-1)
    assert np.isfinite(scores).all() and len(cols) == scores.shape[-1]
    np.savez(
        dest / "evaluation.npz",
        names=names,
        idx=env["idx"],
        arms=arms,
        metrics=cols,
        scores=scores,
        values=vals,
        diagnostics=diag,
        diagnostic_names=["negative_eigenvalues", "negative_mass"]
        + env.get("extras", []),
        seconds=times,
        means=avg.astype("f"),
        truth=truth.astype("f"),
    )
    report = {}
    for k, v in zip(arms, scores.mean(0), strict=True):
        report[k] = dict(zip(cols, v.tolist(), strict=True))
        print(k, v.round(6))
    (dest / "generation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    start()
    score_all(out)
