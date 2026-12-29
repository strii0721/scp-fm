"""Validate a hybrid local representation at fixed total dimension."""

import json
import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_132 import (
    compare,
    evaluation,
    external,
    memo,
    metrics,
    prep,
    rng_seed,
    sample,
    seeds,
    setup,
    state,
    stats,
)
from src.nn.pop_fm.beta.local import kmeans
from src.nn.pop_fm.beta.local.mixed import DepthLocal, attenuate
from src.nn.pop_fm.beta.local.readout import Chi, standard
from src.nn.scp_fm.phi import Phi

out = prep.parent / "exp_133"
options = {
    "ref": (0, 0),
    "soft": (0.35, 0.35),
    "middle": (0.65, 0.65),
    "all": (1, 1),
    "depth_soft": (0.35, 1.0),
    "depth_middle": (0.65, 1.0),
    "swap": (1, 1),
}
arms = ["phi", *options]


def prepare(role):
    setup(role)
    s = DepthLocal.load(prep.parent / "exp_131/shape.npz")
    m = Phi.load(prep.parent / "exp_128/root_fixed")
    e = Chi(m.codec, s, mode="mixed")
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
    return names


def one(task):
    i, seed, r = task
    x, y = sample(i, seed, r)
    m = memo["m"]
    e = memo["enc"]
    s = e.stats
    u = sample(memo["perm"][i], seed, r)[0]
    other = s.residual(s.project(u, e.basis), "mixed")
    full, h = e.lift(e.encode(x))
    base = s.reference_at(*standard(s, e.basis, full), "mixed")
    q, r0 = stats(x), stats(y)
    values = []
    times = []
    draw = int(rng_seed(i, seed, r))
    z = m.coordinates(m.encode(x))
    for k in arms:
        now = time.perf_counter()
        if k == "phi":
            counts = m.decode(z, draw)
        else:
            v = attenuate(h if k != "swap" else base + other, base, *options[k])
            counts = e.reader(v, draw).decode(full, 4)
        times.append(time.perf_counter() - now)
        obs = stats(counts)
        values.append([compare(obs, t) for t in (q, r0)])
    return i, 2 * seeds.index(seed) + r, values, times


def choose(a):
    v = a.mean((0, 1))
    criteria = [0, 1, 8, 9, 5, 12]
    r = v / v[:1]
    quality = r[:, 0, criteria + [11]]
    q = np.exp(np.log(quality).mean(1))
    limit = r[:, 1, criteria].max(1)
    ok = [
        i
        for i, k in enumerate(arms)
        if k not in ("phi", "ref", "swap") and limit[i] <= 1.05
    ]
    choice = arms[min(ok, key=lambda i: q[i])] if ok else None
    return {
        "selection": choice,
        "scores": dict(zip(arms, q.tolist())),
        "max_ratios": dict(zip(arms, limit.tolist())),
    }


def run(dest, workers):
    dest.mkdir(parents=True, exist_ok=True)
    names = prepare("validation")
    tasks = [
        (i, seed, r) for seed in seeds for r in range(2) for i in range(len(names))
    ]
    a = np.empty((6, len(names), len(arms), 2, len(metrics)))
    timing = np.empty(a.shape[:3])
    with get_context("fork").Pool(workers) as pool:
        for count, (i, j, w, t) in enumerate(pool.imap_unordered(one, tasks), 1):
            a[j, i] = w
            timing[j, i] = t
            if count % 32 == 0:
                print(count, len(tasks))
    np.savez(
        dest / "readout.npz",
        values=a,
        timing=timing,
        metrics=metrics,
        arms=arms,
        names=names,
    )
    q = np.load(prep.parent / "exp_132/readout.npz")
    np.testing.assert_allclose(a[:, :, 0], q["values"][:, :, 0], atol=1e-7)
    print("phi matched")
    for k, u in zip(arms, a.mean((0, 1)), strict=True):
        print(k, u[:, [0, 1, 8, 9, 11, 12]].round(5))
    decision = choose(a)
    (dest / "choice.json").write_text(json.dumps(decision, indent=2))
    print(decision)


if __name__ == "__main__":
    run(out, int(os.getenv("WORKERS", "14")))
