"""Compare conservative rounding schemes under a shared marginal readout."""

import json
import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_195 import load, panels, partition, root
from src.cli.scp_fm.exp_195 import out as old
from src.cli.scp_fm.panel_eval import aux, describe, jobs, score
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.neighborhood import Initial, Policy

out = root.parent / "exp_207"

settings = {
    "base": Policy(),
    "initial": Policy(sweeps=0, composition="off"),
    "no_adjust": Policy(composition="off"),
    "early": Policy(composition="initial"),
    "s1": Policy(sweeps=1),
    "s2": Policy(sweeps=2),
    "wide": Policy(block=512),
    **{f"g{k}": Policy(group=k) for k in (4, 8, 16, 32)},
    **{f"g{k}_early": Policy(group=k, composition="initial") for k in (4, 8, 16)},
    "g16_wide": Policy(group=16, block=512),
    "g8_wide": Policy(group=8, block=512),
}
memo = {}


def samples(m, y, seed):
    rng = np.random.default_rng([20703, seed])
    e = rng.normal(size=len(y))
    ulp = np.nextafter(y, np.where(e > 0, np.inf, -np.inf).astype("f"))
    near = (y + e * (np.linalg.norm(y) * 1e-4 / np.linalg.norm(e))).astype("f")
    return [Initial.draw(m, z, seed) for z in (y, ulp, near)]


def shape(m, u, cache, policy):
    sig = policy.group, policy.block, policy.sweeps
    if sig not in cache:
        start = time.perf_counter()
        ans = u.shape(m, policy)
        cache[sig] = ans, time.perf_counter() - start
    x, sec = cache[sig]
    tic = time.perf_counter()
    h = u.finish(m, x, policy)
    return h, sec + time.perf_counter() - tic


def projected(m, y):
    a = m.codec.basis.projected(pad(y)).astype(float)
    return np.cov(a.T)


def measure(m, y, stats):
    f = describe(y, stats)
    return f, projected(m, y)


def stable(g, h, p, q):
    v = score(h, g)
    return np.r_[np.mean(p != q), v[:3], v[5], aux(h, g)[:2]]


def experiment(i):
    m = memo["m"]
    stats = memo["stats"]
    cells = memo["cells"]
    start = memo["offset"][i]
    n = memo["sizes"][i]
    indices = np.random.default_rng([20702, i]).choice(n, 128, replace=n < 128)
    x = cells[start + indices]
    seed = 20704 + i
    u = m.coordinates(m.encode(x))
    ref, cov = measure(m, x, stats)
    tic = time.perf_counter()
    inputs = samples(m, u, seed)
    initial = (time.perf_counter() - tic) / 3
    caches = [{} for _ in inputs]
    baseline = m.decode(u, seed)
    rows = []
    checks = np.sort(inputs[0].counts, axis=0)
    depth = inputs[0].counts.sum(1)
    for key, policy in settings.items():
        y, t = shape(m, inputs[0], caches[0], policy)
        if key == "base":
            np.testing.assert_array_equal(y, baseline)
        np.testing.assert_array_equal(y.sum(1), depth)
        np.testing.assert_array_equal(np.sort(y, axis=0), checks)
        f, v = measure(m, y, stats)
        diff = np.linalg.norm(cov - v) / np.linalg.norm(cov)
        cycle = np.linalg.norm(m.coordinates(m.encode(y)) - u)
        values = np.r_[score(f, ref), aux(f, ref), diff, cycle, t, initial]
        for state, cache in zip(inputs[1:], caches[1:], strict=True):
            h, _ = shape(m, state, cache, policy)
            values = np.r_[values, stable(f, describe(h, stats), y, h)]
        rows.append(values)
    return i, np.stack(rows)


def fit(s, workers):
    dest = out / s
    dest.mkdir(exist_ok=True, parents=True)
    m = load("top16", old / s)
    _, x, idx, sizes, genes = partition(s, "train", True)
    np.testing.assert_array_equal(m.genes, genes)
    ids = np.random.default_rng(20701).choice(len(idx), 16, replace=False)
    memo.update(
        cells=x,
        sizes=sizes,
        offset=np.r_[0, np.cumsum(sizes)],
        stats=dict(np.load(root / s / "statistics.npz")),
        m=m,
    )
    with get_context("fork").Pool(workers) as pool:
        rows = dict(jobs(pool, experiment, list(ids)))
    memo.clear()
    v = np.stack([rows[i] for i in ids])
    assert v.shape == (16, len(settings), 34) and np.isfinite(v).all()
    np.savez(
        dest / "train.npz",
        values=v,
        arms=list(settings),
        names=genes[idx[ids]],
        sizes=sizes[ids],
    )
    print(s, "verified", v.mean(0)[:, [1, 2, 13, 16, 20, 21, 27, 28]])
    return v.mean(0)


def select(raw):
    relative = raw / raw[:, 0:1].clip(1e-12)
    fidelity = relative[..., [2, 1, 16, 13]]
    stability = relative[..., [20, 21, 27, 28]]
    a = fidelity.mean((0, 2))
    b = stability.mean((0, 2))
    ok = (fidelity <= np.array([1.03, 1.03, 1.15, 1.10])).all((0, 2))
    names = np.array(list(settings))
    valid = np.flatnonzero(ok & (names != "base"))
    if not len(valid):
        valid = np.flatnonzero(names != "base")
    chosen = names[valid[(a + b)[valid].argmin()]]
    return dict(
        names=list(settings),
        keep=ok.tolist(),
        fidelity=a.tolist(),
        stability=b.tolist(),
        best_fidelity=names[a.argmin()],
        chosen=chosen,
        passed=bool(ok[list(names).index(chosen)]),
    )


if __name__ == "__main__":
    v = np.stack([fit(s, int(os.getenv("WORKERS", 5))) for s in ["H1", *panels]])
    decision = select(v)
    print(decision)
    (out / "decision.json").write_text(json.dumps(decision, indent=2))
