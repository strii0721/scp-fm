"""Does multivariate shape survive the readout into the original 18080 counts?"""

import json
import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_131 import difference, evaluation, modes, statistics
from src.cli.pop_fm.score_096 import measure, score, seeds, setup, state
from src.cli.pop_fm.score_096 import metrics as original
from src.cli.pop_fm.score_096 import out as prep
from src.cli.scp_fm.exp_130 import rng_seed
from src.nn.pop_fm.beta.local import JointShape, kmeans, nearest
from src.nn.pop_fm.beta.local.readout import Chi
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.phi import Phi

out = prep.parent / "exp_132"
labels = ["phi", "moments", *modes, "wave_swapped", "local_swapped"]
metrics = original + [
    "external_local",
    "projected_sliced",
    "projected_tv",
    "projected_tail",
    "projected_local",
    "wave",
    "whitened_sliced",
]
memo = {}


def external(a):
    s = state["stats"]
    x = expression(pad(a))
    return (x - s["mean"]) @ s["components"][:10].T


def stats(a):
    p = memo["s"].project(a, memo["enc"].basis)
    s = statistics(p, memo["eval"])
    v = (external(a) - memo["mu"]) / memo["sd"]
    ix = nearest(v, memo["centers"])[0]
    u = np.einsum("nk,ni,nj->kij", np.eye(11)[ix], v, v) / len(v)
    return measure(a, state["stats"]), u, s


def compare(o, v):
    return np.r_[score(o[0], v[0]), np.linalg.norm(o[1] - v[1]), difference(o[2], v[2])]


def sample(i, seed, r):
    t = memo["names"][i]
    ix = np.random.default_rng([12601, i, 128, seed, r]).choice(
        state["targets"][t], (2, 128), replace=False
    )
    return state["ref"][ix]


def one(task):
    i, seed, r = task
    x, y = sample(i, seed, r)
    m = memo["m"]
    s = memo["s"]
    e = memo["enc"]
    u = sample(memo["perm"][i], seed, r)[0]
    a = s.project(x, e.basis)
    b = s.project(u, e.basis)
    true = np.asarray(m.encode(x))
    z = m.coordinates(true)
    full, old = m.lift(z)
    q, r0 = stats(x), stats(y)
    values = []
    times = []
    initial = np.mean(a, 0)
    cov = np.cov(a.T, ddof=0)
    draw = int(rng_seed(i, seed, r))
    for k in labels:
        now = time.perf_counter()
        if k == "phi":
            counts = m.decode(z, draw)
        else:
            mode = k.split("_")[0]
            v = None
            if mode == "moments":
                mode = "local"
            else:
                v = s.vector(a, mode).astype("f")
                if k.endswith("_swapped"):
                    v = (
                        s.reference_at(initial, cov, mode) + s.residual(b, mode)
                    ).astype("f")
            e.mode = mode
            counts = e.reader(v, draw).decode(full, 4)
            if k == "local" and i == 0:
                raw = e.encode(x)
                h, w = e.lift(raw)
                np.testing.assert_allclose(h, full, atol=0.0001, rtol=0.0001)
                np.testing.assert_allclose(w, v)
        times.append(time.perf_counter() - now)
        obs = stats(counts)
        values.append([compare(obs, t) for t in (q, r0)])
    return i, 2 * seeds.index(seed) + r, values, times, compare(q, r0)


def run(role, dest, workers):
    setup(role)
    dest.mkdir(exist_ok=True, parents=True)
    s = JointShape.load(prep.parent / "exp_131/shape.npz")
    m = Phi.load(prep.parent / "exp_128/root_fixed")
    e = Chi(m.codec, s)
    names = [k for k, v in state["targets"].items() if len(v) >= 256]
    idx = np.random.default_rng(13003).permutation(len(names))
    perm = np.empty_like(idx)
    perm[idx] = np.roll(idx, 1)
    ids = np.random.default_rng(13201).choice(
        state["ntc"]["train"], 8192, replace=False
    )
    v = np.vstack([external(state["c"][j]) for j in np.array_split(ids, 32)])
    mu = v.mean(0)
    sd = v.std(0).clip(1e-6)
    centers = kmeans((v - mu) / sd, 11, 13202)
    memo.update(
        m=m,
        enc=e,
        s=s,
        names=names,
        perm=perm,
        eval=evaluation(s, m),
        mu=mu,
        sd=sd,
        centers=centers,
    )
    tasks = [
        (i, seed, r) for seed in seeds for r in range(2) for i in range(len(names))
    ]
    a = np.empty((6, len(names), len(labels), 2, len(metrics)))
    timing = np.empty(a.shape[:3])
    pair = np.empty((6, len(names), len(metrics)))
    with get_context("fork").Pool(workers) as pool:
        for count, (i, j, w, t, p) in enumerate(pool.imap_unordered(one, tasks), 1):
            a[j, i] = w
            timing[j, i] = t
            pair[j, i] = p
            if count % 32 == 0:
                print("completed", count, len(tasks))
    np.savez(
        dest / "readout.npz",
        values=a,
        timing=timing,
        pair=pair,
        metrics=metrics,
        arms=labels,
        names=names,
    )
    if role == "validation":
        q = np.load(prep.parent / "exp_130/audit.npz")
        np.testing.assert_allclose(
            a[:, :, 0, :, :12],
            q["trials"][:, :, list(q["arms"]).index("true")],
            atol=1e-7,
        )
        print("phi matched")
    report = {}
    for k, u in zip(labels, a.mean((0, 1)), strict=True):
        print(k, u[:, [0, 1, 2, 8, 9, 11, 12, 13, 16]].round(5))
        report[k] = u.tolist()
    (dest / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run("validation", out, int(os.getenv("WORKERS", "14")))
