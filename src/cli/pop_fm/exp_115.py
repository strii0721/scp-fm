"""Stress-test equal first and second moments and independently scored distribution shapes."""

import json
import os
from itertools import product
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.exp_110 import detect
from src.cli.pop_fm.score_096 import measure, metrics, out, score, seeds, setup, state
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.pop_fm.beta.histograms import Histograms, features

dest = out.parent / "exp_115"
arms = ["mixture", "depth", "eight", "permuted"]


def rms(x):
    return np.sqrt(np.mean(x**2))


def normalized(x):
    return (x - x.mean(0)) / x.std(0).clip(1e-8)


def compare(a, b, x, y):
    return np.r_[
        score(a, b),
        rms(detect(x) - detect(y)),
        rms(normalized(a["proj"]) - normalized(b["proj"])),
    ]


def parity(parent, axis, pairs):
    n = len(parent)
    order = np.argsort(axis)
    lo = order[: pairs * 3].reshape(3, -1)
    hi = order[::-1][: pairs * 3].reshape(3, -1)
    a = parent.copy()
    a[:, lo] = np.minimum(parent[:, lo], parent[:, hi])
    a[:, hi] = np.maximum(parent[:, lo], parent[:, hi])
    result = [[], []]
    for v in product(range(2), repeat=3):
        c = a.copy()
        for j in range(3):
            if v[j]:
                c[:, lo[j]] = a[:, hi[j]]
                c[:, hi[j]] = a[:, lo[j]]
        result[sum(v) % 2].append(c)
    return [np.stack(row).reshape(n * 4, -1) for row in result]


def challenge(seed):
    b = spec["model"]
    h = spec["hist"]
    readout = spec["readout"]
    rng = np.random.default_rng([11500, seed])
    ref = state["c"][rng.choice(spec["pool"], 33, replace=False)]
    template = rng.binomial(ref[0], 0.25).astype("i4")
    depth = [np.repeat([1, 3], [64, 64]), np.repeat([0, 2, 4], [16, 96, 16])]
    a, v = [template * (2 ** s[:, None]) for s in depth]
    a0, v0 = [b.encode(x) for x in (a, v)]
    np.testing.assert_allclose(a0, v0, atol=5e-5)
    full = b.lift((a0 + v0) / 2)
    d = readout.decoder(b.basis, 128, seed)
    y = d.decode(full, 2)

    def dist(x, y):
        return rms(np.sort(np.log(x.sum(1))) - np.sort(np.log(y.sum(1))))

    z = [
        h.decoder(readout, b.basis, h.encode(x), 128, seed).decode(full, 2)
        for x in (a, v)
    ]
    one = [
        np.max(abs(a0 - v0)),
        np.linalg.norm(h.encode(a) - h.encode(v)),
        dist(a, v),
        dist(z[0], z[1]),
        dist(a, y),
        dist(v, y),
        dist(a, z[0]),
        dist(v, z[1]),
    ]
    records = []
    axis = h.axes @ h.operator[2:, 2]
    for pairs in [3, 9, 27, 63]:
        a, v = parity(ref[1:], axis, pairs)
        aa, vv = [b.encode(x) for x in (a, v)]
        np.testing.assert_allclose(aa, vv, atol=5e-5)
        full = b.lift((aa + vv) / 2)
        hist = [h.encode(x) for x in (a, v)]
        y, z = [h.decoder(readout, b.basis, t, 128, seed).decode(full, 2) for t in hist]

        def pc(x):
            return np.sort(((features(x, h.axes) - h.center) @ h.operator)[:, 2])

        qa, qv, qy, qz = map(pc, (a, v, y, z))
        wrong = rms(qa - qz) + rms(qv - qy)
        correct = rms(qa - qy) + rms(qv - qz)
        records.append(
            [
                pairs,
                np.max(abs(aa - vv)),
                np.linalg.norm(hist[0] - hist[1]),
                rms(qa - qv),
                rms(qy - qz),
                wrong - correct,
                np.mean((qa - qv) * (qy - qz)),
            ]
        )
    return one, records


def job(arg):
    a, v, _, j = sample(arg)
    i, t, seed, r = arg
    b = spec["model"]
    h = spec["hist"]
    read = spec["readout"]
    ma, mv = [measure(x, state["stats"]) for x in (a, v)]
    n = len(a)
    other = sample(((i + 17) % 50, spec["names"][(i + 17) % 50], seed, r))[0]
    z = b.encode(a)
    full = b.lift(z)
    ha, hv, ho = [h.encode(x) for x in [a, v, other]]
    results = []
    errors = []
    for method in arms:
        if method == "mixture":
            d = read.decoder(b.basis, n, seed)
        else:
            d = h.decoder(
                read,
                b.basis,
                ho if method == "permuted" else ha,
                n,
                seed,
                1 if method == "depth" else 8,
            )
        y = d.decode(full, 2)
        p = measure(y, state["stats"])
        results.append([compare(p, m, y, x) for m, x in [(ma, a), (mv, v)]])
        errors.append([p["mean"][j] - ma["mean"][j], np.linalg.norm(h.encode(y) - ha)])
    return results, errors, [ha, hv]


def main():
    dest.mkdir(exist_ok=True)
    setup()
    names = sorted(state["targets"])
    v = np.load(out / "validation.npz")
    assert list(v["names"]) == names
    spec["names"] = names
    spec["target"] = v["idx"]
    ref = PopulationCodec.load(out.parent / "exp_100/codec.npz")
    b = BlockCodec.load(out.parent / "exp_108/h3072_r16.npz", ref)
    spec["model"] = b
    read = Hurdle.load(out.parent / "exp_111/hurdle.npz")
    spec["readout"] = read
    selection = np.random.default_rng(11000).choice(
        state["ntc"]["train"], 8192, replace=False
    )
    h = Histograms.fit(state["c"][selection], b.basis, read)
    h.save(dest / "hist.npz")
    spec["hist"] = h
    spec["pool"] = np.setdiff1d(state["ntc"]["train"], selection)
    tasks = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "7"))) as pool:
        dep, pa = [np.array(x) for x in zip(*pool.map(challenge, seeds), strict=True)]
        np.savez(dest / "challenge.npz", depth=dep, parity=pa)
        print("equal-moment", dep.mean(0), pa.mean(0))
        res = []
        for i, row in enumerate(pool.imap(job, tasks)):
            res.append(row)
            if i % 25 == 24:
                print("evaluated", i + 1)
    y, d, codes = [
        np.array(x).reshape((6, 50) + np.shape(x[0])) for x in zip(*res, strict=True)
    ]
    np.testing.assert_allclose(
        y[:, :, 0, :, :-1],
        np.load(out.parent / "exp_111/scores.npz")["values"][:, :, 3],
        atol=1e-6,
    )
    assert np.isfinite(y).all()
    np.savez(
        dest / "scores.npz",
        names=names,
        arms=arms,
        metrics=metrics + ["detection_count_fraction_w2", "standardized_slices"],
        values=y,
        errors=d,
        histograms=codes,
    )
    report = {}
    avg = y.mean((0, 1))
    for i, k in enumerate(arms):
        ratio = (avg[i, 1] / avg[0, 1])[[0, 1, 5, 8, 9, 12]]
        report[k] = dict(
            input=avg[i, 0].tolist(),
            independent=avg[i, 1].tolist(),
            target=float(np.sqrt(np.mean(d[:, :, i, 0] ** 2))),
            histogram_error=float(np.mean(d[:, :, i, 1])),
            ratio=ratio.tolist(),
        )
        print(k, ratio.round(5), avg[i, 0, -3:].round(5))
    (dest / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
