"""Test equal-dimensional shape features without conflating them with integer readout."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.score_096 import out as prep
from src.cli.pop_fm.score_096 import seeds, setup, state
from src.nn.pop_fm.beta.local import JointShape, centered, kmeans, nearest, white
from src.nn.scp_fm.phi import Phi

out = prep.parent / "exp_131"
memo = {}
modes = ["hist", "wave", "local"]
arms = ["pair", "moments", *modes] + [k + "_swapped" for k in modes]
metrics = [
    "sliced",
    "cluster_tv",
    "tail",
    "local_second",
    "independent_wave",
    "whitened_sliced",
]


def train(m, ntc, data):
    ids = np.random.default_rng(11000).choice(ntc, 8192, replace=False)
    b = m.codec.model.codec.basis
    a = np.vstack([JointShape.points(data[j], b) for j in np.array_split(ids, 32)])
    return JointShape.fit(a, m.codec.readout.factors)


def initial(m, s, n, seed):
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((n, 50), dtype="f")
    idx = rng.integers(len(m.codec.readout.factors), size=n)
    return (np.sqrt(0.96) * m.codec.readout.factors[idx] + 0.2 * h) @ s.from_factors


def evaluation(s, m):
    x = m.codec.readout.factors @ s.from_factors
    rng = np.random.default_rng(13102)
    u = rng.normal(size=(8, 256))
    u /= np.linalg.norm(u, axis=0)
    c = kmeans(x, 11, 13103)
    limit = np.quantile(nearest(x, c)[1], 0.95)
    w = rng.normal(size=(8, 384)) / np.sqrt(8) * np.tile([0.8, 1.2, 2.0, 3.0], 96)
    return dict(c=c, limit=limit, u=u, w=w)


def statistics(x, e):
    c = e["c"]
    idx, dist = nearest(x, c)
    p = np.bincount(idx, minlength=len(c)) / len(x)
    gram = np.einsum("nk,ni,nj->kij", np.eye(len(c))[idx], x, x) / len(x)
    w = x @ e["w"]
    return (
        np.sort(x @ e["u"], axis=0),
        p,
        (dist > e["limit"]).mean(),
        gram,
        np.r_[np.cos(w).mean(0), np.sin(w).mean(0)],
        np.sort(white(x) @ e["u"], axis=0),
    )


def difference(t, q):
    z = [a - b for a, b in zip(t, q, strict=True)]

    def rms(y):
        return float(np.mean(y * y) ** 0.5)

    return [
        rms(z[0]),
        np.abs(z[1]).sum() / 2,
        abs(z[2]),
        np.linalg.norm(z[3]),
        rms(z[4]),
        rms(z[5]),
    ]


def parity(model, s):
    # Factorial product with equal marginal counts and covariance, opposite triple parity.
    signs = np.array(list(np.ndindex(*(2,) * 7))) * 2.0 - 1.0
    x = np.column_stack([signs[:, :2], signs[:, 0] * signs[:, 1], signs[:, 2:]])
    y = x.copy()
    y[:, 2] *= -1
    np.testing.assert_array_equal(x.T @ x, y.T @ y)
    np.testing.assert_array_equal(np.sort(x, axis=0), np.sort(y, axis=0))
    a, b = centered(x)
    check = {}
    for k in modes:
        tx, ty = [s.vector(q, k) for q in [x, y]]
        vals = []
        for seed in range(16):
            init = initial(model, s, len(x), 13104 + seed)
            vals.append(
                [
                    np.prod(s.solve(init, a, b, t, k)[:, :3], axis=1).mean()
                    for t in (tx, ty)
                ]
            )
        stats = np.array(vals)
        check[k] = [
            np.linalg.norm(tx - ty),
            *stats.mean(0),
            int((stats[:, 0] > stats[:, 1]).sum()),
        ]
    return check


def select(i, seed, r):
    t = memo["names"][i]
    return np.random.default_rng([12601, i, 128, seed, r]).choice(
        state["targets"][t], (2, 128), replace=False
    )


def job(arg):
    i, seed, r = arg
    m = memo["model"]
    s = memo["s"]
    b = m.codec.model.codec.basis
    ia, ib = select(i, seed, r)
    io = select(memo["perm"][i], seed, r)[0]
    x, y, swap = [s.project(state["ref"][j], b) for j in (ia, ib, io)]
    e = memo["eval"]
    t = [statistics(q, e) for q in (x, y)]
    init = initial(m, s, 128, [13105, i, seed, r])
    a, c = centered(x)
    updates = [s.solve(init, a, c)]
    for change in [False, True]:
        for k in modes:
            z = (
                s.vector(x, k)
                if not change
                else s.residual(swap, k) + s.reference_at(a, c, k)
            )
            updates.append(s.solve(init, a, c, z, k))
    values = [[difference(t[0], t[1])] * 2]
    check = []
    for v in updates:
        u = statistics(v, e)
        values.append([difference(u, o) for o in t])
        h, g = centered(v)
        check.append([abs(h - a).max(), abs(g - c).max()])
    return i, 2 * seeds.index(seed) + r, values, check


def run(role, dest, workers):
    dest.mkdir(parents=True, exist_ok=True)
    setup(role)
    m = Phi.load(prep.parent / "exp_128/root_fixed")
    s = train(m, state["ntc"]["train"], state["c"])
    s.save(dest / "shape.npz")
    s = JointShape.load(dest / "shape.npz")
    names = [k for k, v in state["targets"].items() if len(v) >= 256]
    idx = np.random.default_rng(13003).permutation(len(names))
    perm = np.empty_like(idx)
    perm[idx] = np.roll(idx, 1)
    memo.update(names=names, model=m, s=s, perm=perm, eval=evaluation(s, m))
    challenge = parity(m, s)
    print("parity", challenge)
    tasks = [
        (i, seed, r) for seed in seeds for r in range(2) for i in range(len(names))
    ]
    data = np.empty((6, len(names), len(arms), 2, len(metrics)))
    errors = np.empty((6, len(names), len(arms) - 1, 2))
    with get_context("fork").Pool(workers) as pool:
        for n, (i, j, v, w) in enumerate(pool.imap_unordered(job, tasks), 1):
            data[j, i] = v
            errors[j, i] = w
            if n % 48 == 0:
                print(n, len(tasks))
    np.savez(
        dest / "shape_scores.npz",
        metrics=metrics,
        arms=arms,
        names=names,
        values=data,
        errors=errors,
    )
    tab = {"parity": challenge, "max_abs": errors.max((0, 1, 2)).tolist()}
    for k, v in zip(arms, data.mean((0, 1)), strict=True):
        print(k, v.round(6))
        tab[k] = v.tolist()
    (dest / "summary.json").write_text(json.dumps(tab, indent=2))


if __name__ == "__main__":
    run("validation", out, int(os.getenv("WORKERS", "6")))
