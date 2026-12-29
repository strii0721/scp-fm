"""One disjoint pair per condition per trial. No metadata is available to the readout."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.exp_115 import compare
from src.cli.pop_fm.exp_118 import out
from src.cli.pop_fm.score_096 import measure, metrics, seeds, setup, state
from src.nn.pop_fm.beta.histograms import Histograms, features
from src.nn.pop_fm.beta.histograms.comparators import Regression, assemble, rff, rff_parameters
from src.nn.scp_fm.log_chart import aligned_lift, unpack
from src.nn.scp_fm.population import Chart
from src.nn.scp_fm.tau import Tau

arms = ["full", "linear", "nonlinear", "rho", "tau_no_swap", "tau", "empirical"]


def fit_inputs(role):
    setup(role)
    tau = Tau.load(out.parent / "exp_116/model")
    names = sorted(state["targets"])
    genes = dict(zip(tau.model.genes, range(len(tau.model.genes)), strict=True))
    spec.update(
        tau=tau,
        target=np.array([genes[t] for t in names]),
        factors=Histograms.load(out / "factors.npz"),
        W=rff_parameters(),
        models={k: Regression.load(out / f"{k}.npz") for k in arms[:3]},
    )
    assert tau.model.codec.orthogonal
    return names


def covariance(b, z):
    return unpack(
        Chart(b).convert(z.astype(float)), b.depth_index, 49, b.basis.log_depth
    )


def job(arg):
    a, v, _, j = sample(arg)
    seed = arg[2]
    n = len(a)
    tau = spec["tau"]
    b = tau.model.codec
    s = state["stats"]
    ma, mv = [measure(x, s) for x in (a, v)]
    za, zv = b.encode(a), b.encode(v)
    ca, cv = covariance(b, za), covariance(b, zv)
    ha = tau.hist.encode(a)
    h = spec["factors"]
    harmonic = rff((features(a, h.axes) - h.center) @ h.operator, spec["W"]).mean(
        0, dtype=float
    )
    values, errors, means, C = [], [], [], []
    for kind in arms:
        c = ca
        if kind == "empirical":
            x, m, cy = a, ma, ca
        else:
            if kind in spec["models"]:
                model = spec["models"][kind]
                z = assemble(b, ma["mean"], za, harmonic, kind, model.extra).astype("f")
                full, hist, c = model.lift(z, b)
            else:
                full, hist = aligned_lift(b, za.astype(float)), ha
            if kind == "rho":
                d = tau.readout.decoder(b.basis, n, seed)
            else:
                d = tau.hist.decoder(tau.readout, b.basis, hist, n, seed)
            x = d.marginal(full) if kind == "tau_no_swap" else d.decode(full, 2)
            m = measure(x, s)
            cy = covariance(b, b.encode(x))
        values.append([compare(m, mm, x, q) for mm, q in [(ma, a), (mv, v)]])
        errors.append([m["mean"][j] - mm["mean"][j] for mm in (ma, mv)])
        means.append(m["mean"].astype("f"))
        C.append((c, cy))
    return (
        values,
        errors,
        means,
        mv["mean"].astype("f"),
        np.array(C, dtype="f"),
        cv.astype("f"),
        n,
    )


def summarize(res, names, dest):
    trials = len(res) // len(names)
    y, e, m, b, C, B, n = [
        np.array(x).reshape((trials, len(names)) + np.shape(x[0]))
        for x in zip(*res, strict=True)
    ]
    assert np.isfinite(y).all()
    hit = np.stack(
        [
            [
                cdist(a[:, j], v).argmin(1) == np.arange(len(names))
                for a, v in zip(m, b, strict=True)
            ]
            for j in range(len(arms))
        ],
        axis=-1,
    )
    A = C.reshape((*C.shape[:4], -1)).astype(float)
    Q = B.reshape((*B.shape[:2], -1)).astype(float)
    center = np.sum(
        (A - A.mean(1, keepdims=True))
        * (Q - Q.mean(1, keepdims=True))[:, :, None, None],
        axis=-1,
    )
    diff = np.sum((A - Q[:, :, None, None]) ** 2, axis=-1)
    hits = np.array(
        [
            [
                [
                    [
                        cdist(a[:, j, k], v).argmin(1) == np.arange(len(names))
                        for k in range(2)
                    ]
                    for j in range(len(arms))
                ]
                for a, v in zip(A, Q, strict=True)
            ]
        ]
    )[0].transpose(0, 3, 1, 2)
    names_metrics = metrics + ["detection_count_fraction_w2", "standardized_slices"]
    dest.mkdir(exist_ok=True)
    np.savez(
        dest / "scores.npz",
        names=names,
        arms=arms,
        metrics=names_metrics,
        values=y,
        errors=e,
        hits=hit,
        centered=center,
        mse=diff,
        cov_hits=hits,
        n=n,
        seed=seeds,
    )
    report = {}
    avg = y.mean((0, 1))
    signal = center.mean((0, 1))
    for i, k in enumerate(arms):
        report[k] = dict(
            input=avg[i, 0].tolist(),
            independent=avg[i, 1].tolist(),
            target=np.sqrt((e[:, :, i] ** 2).mean((0, 1))).tolist(),
            recall=float(hit[:, :, i].mean()),
            cov_recall=hits[:, :, i].mean((0, 1)).tolist(),
            signal=signal[i].tolist(),
            ratio=(signal[i] / signal[-1, 0]).tolist(),
            mse=diff[:, :, i].mean((0, 1)).tolist(),
        )
        print(
            k,
            round(report[k]["recall"], 4),
            np.round(report[k]["ratio"], 4),
            avg[i, 1, [0, 1, 5, 8, 9, 11, 12, 13]].round(6),
        )
    (dest / "comparison.json").write_text(json.dumps(report, indent=2))


def run(role, dest):
    names = fit_inputs(role)
    tasks = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "10"))) as pool:
        res = []
        for row in pool.imap(job, tasks):
            res.append(row)
            if len(res) % 25 == 0:
                print("scored", len(res), len(tasks))
    summarize(res, names, dest)


if __name__ == "__main__":
    run("validation", out)
