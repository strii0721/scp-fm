"""Matched H1 independent samples. No original counts or latent residual at decoding."""

import json
import time
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.h1 import g, groups, load, out
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.cross_moments.flow import PopulationFlow
from src.nn.pop_fm.beta.full_panel import Decoder, pad

metrics = [
    "sw2",
    "centered_sw2",
    "mean_l2",
    "variance_mae",
    "zero_mae",
    "corr_rmse",
    "mean_r2",
    "var_r2",
    "cluster_tv",
    "tail_error",
    "count_l2",
    "depth_w2",
]
labels = ["marginal", "joint", "compressed_marginal", "compressed", "empirical"]
seeds = [17, 43, 89]
state = {}


def setup(role="validation"):
    a = np.load(out / "axes.npz")
    b = Basis(a["center"], np.ascontiguousarray(a["axes"]), float(a["log_depth"]))
    s = dict(np.load(out / "statistics.npz"))
    f = PopulationFlow.load(out / "flow.npz")
    ntc = dict(np.load(out / "controls.npz"))
    state.update(
        c=load("train"),
        ntc=ntc,
        ref=load(role),
        basis=b,
        stats=s,
        flow=f,
        targets=groups(role),
    )


def measure(y, s):
    if (
        y.shape[1] != len(s["mean"])
        or y.dtype.kind not in "iu"
        or y.min() < 0
        or y.sum(1).min() <= 0
    ):
        raise ValueError("Expected integer population with valid libraries")
    x = expression(pad(y))
    p = (x - s["mean"]) @ s["components"].T
    proj = np.sort(p.astype(float) @ s["directions"], axis=0)
    d = cdist(p[:, :10], s["centers"])
    m = x.mean(0, dtype=float)
    q = x[:, s["selected"]].astype(float) - m[s["selected"]]
    norm = np.linalg.norm(q, axis=0)
    ok = norm > 1e-10
    q /= norm.clip(1e-10)
    idx = np.triu_indices(len(norm), 1)
    return dict(
        proj=proj,
        mean=m,
        var=x.var(0, ddof=1, dtype=float),
        zero=(y == 0).mean(0),
        count=y.mean(0),
        depth=np.log(y.sum(1)).astype(float).copy(),
        corr=(q.T @ q)[idx],
        eligible=ok[idx[0]] & ok[idx[1]],
        props=np.bincount(d.argmin(1), minlength=8) / len(y),
        tail=(d.min(1) > s["limit"]).mean(),
    )


def score(a, b):
    d = a["proj"] - b["proj"]

    def rms(x):
        return np.sqrt(np.mean(x * x))

    def r2(k):
        return 1 - np.sum((a[k] - b[k]) ** 2) / np.sum((b[k] - b[k].mean()) ** 2).clip(
            1e-12
        )

    return np.array(
        [
            rms(d),
            rms(d - d.mean(0)),
            np.linalg.norm(a["mean"] - b["mean"]),
            np.mean(abs(a["var"] - b["var"])),
            np.mean(abs(a["zero"] - b["zero"])),
            rms((a["corr"] - b["corr"])[b["eligible"]]),
            r2("mean"),
            r2("var"),
            0.5 * abs(a["props"] - b["props"]).sum(),
            abs(a["tail"] - b["tail"]),
            np.linalg.norm(a["count"] - b["count"]),
            rms(np.sort(a["depth"]) - np.sort(b["depth"])),
        ]
    )


def job(args):
    ci, t, seed, r = args
    ids = state["targets"][t]
    n = min(128, len(ids) // 2)
    rng = np.random.default_rng([9630, ci, seed, r])
    i, j = rng.choice(ids, (2, n), replace=False)
    a = state["ref"][i]
    v = state["ref"][j]
    s = state["stats"]
    ref = [measure(x, s) for x in (a, v)]
    b = state["basis"]
    f = state["flow"]
    start = time.perf_counter()
    z = b.encode(pad(a))
    h = f.chart.encode(z)
    decoded = f.chart.restore(h)
    elapsed = time.perf_counter() - start
    u = b.encode(pad(v))
    bank = state["c"][rng.choice(state["ntc"]["train"], n, replace=False)]
    decoder = Decoder(b, bank, seed)
    scores = []
    diag = []
    for code in [z, decoded]:
        now = time.perf_counter()
        y = decoder.marginal(code)
        mid = time.perf_counter()
        aligned, e = decoder.shape(y, code, 2, return_path=True)
        end = time.perf_counter()
        assert np.array_equal(y.sum(1), aligned.sum(1))
        assert np.array_equal(np.sort(y, axis=0), np.sort(aligned, axis=0))
        diag.append([elapsed, mid - now, end - mid, e[0], e[-1], np.mean(y != aligned)])
        for value in [y, aligned]:
            m = measure(value, s)
            scores.append([score(m, x) for x in ref])
    scores.append([score(ref[0], x) for x in ref])
    return scores, diag, np.stack((z[:g], u[:g])), np.stack((h, f.chart.encode(u))), n


def main():
    setup()
    names = sorted(state["targets"])
    tasks = [
        (ci, t, seed, r)
        for seed in seeds
        for r in range(2)
        for ci, t in enumerate(names)
    ]
    with get_context("fork").Pool(14) as pool:
        res = []
        for v in pool.imap(job, tasks, chunksize=1):
            res.append(v)
            if len(res) % 25 == 0:
                print("verified", len(res), len(tasks))
    scores, diag, mean, latent, n = [
        np.stack(a).reshape((6, len(names)) + np.shape(a[0]))
        for a in zip(*res, strict=True)
    ]
    assert np.isfinite(scores).all()
    recalls = []
    for x in [mean, latent]:
        rec = np.stack(
            [cdist(v[:, 0], v[:, 1]).argmin(1) == np.arange(len(names)) for v in x]
        )
        recalls.append(rec)
    np.savez(
        out / "scores.npz",
        scores=scores,
        diag=diag,
        hits=recalls,
        n=n,
        names=names,
        arms=labels,
        metrics=metrics,
    )
    summary = dict(
        recall=np.mean(recalls, (1, 2)).tolist(),
        diagnostics=diag.mean((0, 1)).tolist(),
        metrics=metrics,
        arms=labels,
        scores=scores.mean((0, 1)).tolist(),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("recall", summary["recall"])
    for name, v in zip(labels, scores.mean((0, 1)), strict=True):
        print(name, v.round(6))


if __name__ == "__main__":
    main()
