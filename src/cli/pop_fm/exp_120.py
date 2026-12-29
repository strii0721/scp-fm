"""Does a fixed depth partition lock away covariance information?"""

import json
import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.exp_115 import compare
from src.cli.pop_fm.score_096 import measure, metrics, seeds, state
from src.cli.pop_fm.score_096 import out as prep
from src.cli.pop_fm.score_118 import covariance, fit_inputs
from src.nn.pop_fm.beta.cross_moments import exchange, recolor
from src.nn.pop_fm.beta.full_panel import match_moves, pad
from src.nn.scp_fm.log_chart import aligned_lift

out = prep.parent / "exp_120"
modes = ["fixed", "overlap", "global"]
steps = [2, 4, 8]
arms = [f"{m}_{n}" for m in modes for n in steps]


def job(arg):
    a, v, _, j = sample(arg)
    seed = arg[2]
    t = spec["tau"]
    b = t.model.codec
    s = state["stats"]
    z = b.encode(a).astype(float)
    full = aligned_lift(b, z)
    ma, mv = measure(a, s), measure(v, s)
    d = t.hist.decoder(t.readout, b.basis, t.hist.encode(a), len(a), seed)
    start = time.perf_counter()
    initial = d.marginal(full)
    q, c = b.basis.moments(full)
    scores = b.basis.projected(pad(initial)).astype(float)
    goal = recolor(scores, np.log(initial.sum(1)), c) + q
    error = scores - goal
    prep = time.perf_counter() - start
    depth = initial.sum(1)
    ordered = np.sort(initial, axis=0)
    values, checks = [], []
    covs = [c, covariance(b, b.encode(v)), covariance(b, b.encode(initial))]
    elapsed = 0

    def observe(step, y, cost):
        nonlocal elapsed
        if step not in steps:
            return
        elapsed += time.perf_counter() - begin[0]
        assert np.array_equal(y.sum(1), depth)
        assert np.array_equal(np.sort(y, axis=0), ordered)
        m = measure(y, s)
        values.append([compare(m, w, y, x) for w, x in [(ma, a), (mv, v)]])
        C = covariance(b, b.encode(y))
        covs.append(C)
        checks.append(
            [
                prep,
                elapsed,
                cost,
                np.mean(y != initial),
                m["mean"][j] - ma["mean"][j],
                np.sum((C - c) ** 2),
            ]
        )
        begin[0] = time.perf_counter()

    for mode in modes:
        begin = [time.perf_counter()]
        elapsed = 0.0
        _, trace = exchange(
            pad(initial),
            b.basis.axes,
            error,
            seed,
            8,
            True,
            balance=match_moves,
            block=256,
            strata=mode,
            observe=observe,
        )
        assert np.all(np.diff(trace) <= 0)
    return values, checks, np.array(covs, dtype="f")


def main():
    out.mkdir(parents=True, exist_ok=True)
    names = fit_inputs("validation")
    tasks = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "8"))) as pool:
        rows = []
        for r in pool.imap(job, tasks):
            rows.append(r)
            if len(rows) % 25 == 0:
                print("verified", len(rows))
    y, d, C = [
        np.array(x).reshape((6, len(names)) + np.shape(x[0]))
        for x in zip(*rows, strict=True)
    ]
    with np.load(out.parent / "exp_118/scores.npz") as x:
        np.testing.assert_allclose(
            y[:, :, 0], x["values"][:, :, list(x["arms"]).index("tau")], atol=1e-7
        )
    V = C.reshape((6, len(names), len(arms) + 3, -1)).astype(float)
    V = V - V.mean(1, keepdims=True)
    A = V[:, :, 0]
    B = V[:, :, 1]
    D = V[:, :, 3:]
    cross = (D * B[:, :, None]).sum(-1)
    baseline = (A * B).sum(-1)
    a = (A * A).sum(-1)
    mag = (D * D).sum(-1)
    cos = (D * A[:, :, None]).sum(-1) / np.sqrt(mag * a[:, :, None]).clip(1e-9)
    vsB = ((C[:, :, 3:] - C[:, :, 1:2]) ** 2).sum((-1, -2))
    np.savez(
        out / "scores.npz",
        names=names,
        arms=arms,
        values=y,
        metrics=metrics + ["detection_count_fraction_w2", "standardized_slices"],
        checks=d,
        cross=cross,
        baseline=baseline,
        power=mag,
        base_power=a,
        cosine=cos,
        mse_b=vsB,
    )
    report = {}
    for i, k in enumerate(arms):
        v = y[:, :, i].mean((0, 1))
        info = d[:, :, i].mean((0, 1))
        r = dict(
            input=v[0].tolist(),
            independent=v[1].tolist(),
            prep=float(info[0]),
            seconds=float(info[1]),
            cost=float(info[2]),
            changed=float(info[3]),
            target=float(np.mean(d[:, :, i, 4] ** 2) ** 0.5),
            input_cov=float(info[5]),
            other_cov=float(vsB[:, :, i].mean()),
            product=float(cross[:, :, i].mean() / baseline.mean()),
            amplitude=float(np.sqrt(mag[:, :, i].mean() / a.mean())),
            cosine=float(cos[:, :, i].mean()),
        )
        report[k] = r
        print(
            k,
            np.round(
                [
                    r[x]
                    for x in [
                        "seconds",
                        "cost",
                        "input_cov",
                        "other_cov",
                        "product",
                        "amplitude",
                        "cosine",
                    ]
                ],
                5,
            ),
            v[:, [0, 1, 2, 5, 9]].round(5),
        )
    (out / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
