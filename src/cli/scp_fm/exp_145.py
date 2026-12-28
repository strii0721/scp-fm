"""Fit single-cell control velocities on the same training rows as psi."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.screens import partition
from src.nn.sc_fm.single import CellCFM, normal_equations, split
from src.nn.scp_fm.chi import LocalFlow

out = root.parent / "exp_145"
memo = {}


def pair(task):
    i, j = task
    a = memo["bg"]
    x = memo["x"]
    ix = memo["control_draws"][i, j]
    c = a[ix]
    n = memo["sizes"][i]
    y = x[memo["edges"][i] + memo["target_draws"][i, j]]
    basis = memo["basis"]
    m = memo["mu"]
    ctrl = memo["base"]
    v, p = split(c, ctrl, basis)
    w, q = split(y, m[i], basis)
    sd = memo["sd"]
    cost = cdist(p / sd, q / sd, "sqeuclidean")
    rows, ot = linear_sum_assignment(cost)
    np.testing.assert_array_equal(rows, np.arange(len(c)))
    r = np.random.default_rng([14502, i, j]).permutation(len(c))
    mat = np.stack([p.T @ p, q.T @ q, p.T @ q[r], p.T @ q[ot]])

    # Orthogonal complement second moments require no dense G by G product.
    def dot(u, v):
        return np.einsum("ij,ij->", u, v)

    trace = np.trace(mat[:, :-1, :-1], axis1=1, axis2=2)
    scalars = np.array([dot(v, v), dot(w, w), dot(v, w[r]), dot(v, w[ot])]) - trace
    assert all(np.isfinite(scalars)) and n >= 2
    return (
        mat / len(c),
        scalars / (len(c) * (v.shape[1] - basis.shape[1])),
        np.array([cost[rows, r].mean(), cost[rows, ot].mean()]),
        n,
    )


def audit(m, bg, genes):
    report = {}
    for method in ["random", "ot", "independent"]:
        for pool in [True, False]:
            a, b = m.matrices[:2]
            h = (
                m.matrices[2 if method == "random" else 3]
                if method != "independent"
                else np.zeros_like(a)
            )
            if pool:
                a, b, h = (
                    0.75 * a + 0.25 * b,
                    0.25 * a + 0.75 * b,
                    0.75 * h + 0.25 * h.T,
                )
            normal = []
            for t in [0.0, 0.1, 0.5, 0.9, 1.0]:
                c, v = normal_equations(a, b, h, t)
                normal.append(
                    np.linalg.norm(c @ np.linalg.solve(c, v) - v) / np.linalg.norm(v)
                )
            q, r = m.operators(method, pool)
            ref, _ = m.operators(method, pool, 128)
            err = np.linalg.norm(q.T @ a @ q - b) / np.linalg.norm(b)
            diff = np.linalg.norm(ref - q) / np.linalg.norm(ref)
            report[method + ("_pool" if pool else "")] = dict(
                normal=max(normal), covariance=err, relative=diff, tail=r
            )
    ctx = tuple(v[0] for v in m.prepare(genes[:2]))
    x = bg[:128]
    for link in (False, True):
        y = m.generate(x, ctx, 17, "ot", link=link)
        assert y.shape == x.shape and y.min() >= 0 and y.sum(1).min() > 0
        z = m.continuous(x, ctx, "random", link=link)
        z0 = m.continuous(x[:1], ctx, "random", link=link)
        np.testing.assert_allclose(z[0][:1], z0[0], atol=1e-6)
        np.testing.assert_allclose(z[1][:1], z0[1], atol=1e-6)
    return report


def build(panel, workers, reference=None, tr=None, dest=None):
    memo.clear()
    start = time.perf_counter()
    if dest is None:
        dest = out / panel
    dest.mkdir(exist_ok=True, parents=True)
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    if tr is None:
        tr = dict(np.load(root / panel / "training.npz"))
    if reference is None:
        reference = LocalFlow.load(root / panel / "model")
    s = reference.field.codec.model
    axes = s.codec.basis.axes.astype(float)
    g = len(genes)
    full = tr["full"]
    ctrl = tr["controls"]
    seed = int(tr["seed"])
    n = len(idx)
    count = full.shape[1] - 1
    base = np.r_[s.baseline.astype(float), np.log(bg[:].sum(1, dtype=float)).mean()]
    mu = full[:, 0, np.r_[np.arange(g), 3 * g]].astype(float)
    drift = mu - base
    drift[np.arange(n), idx] = 0
    shift = tr["weights"] @ drift
    reps = np.stack(
        [
            np.random.default_rng([seed, 3, i]).integers(len(bg), size=128)
            for i in range(len(ctrl))
        ]
    )
    choose = (
        np.random.default_rng(14501)
        .permutation(np.arange(n * count) % len(ctrl))
        .reshape(n, count)
    )
    src = reps[choose]
    tgt = np.stack(
        [
            np.random.default_rng([seed, 2, i]).integers(int(k), size=(count, 128))
            for i, k in enumerate(sizes)
        ]
    )
    q = split(bg[tr["factor_rows"][:2048]], base, axes)[1]
    sd = q.std(0).clip(1.0e-6)
    memo.update(
        bg=bg,
        x=x,
        mu=mu,
        base=base,
        basis=axes,
        sd=sd,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        control_draws=src,
        target_draws=tgt,
    )
    tasks = [(i, j) for i in range(n) for j in range(count)]
    with get_context("fork").Pool(workers) as pool:
        rows = []
        for k, result in enumerate(pool.imap(pair, tasks), 1):
            rows.append(result)
            if k % 200 == 0:
                print(panel, k, len(tasks), round(time.perf_counter() - start, 2))
    mat, tail, cost, sample = [np.stack(v) for v in zip(*rows, strict=True)]
    field = CellCFM(
        axes,
        base,
        genes,
        s.train["profiles"],
        idx,
        shift,
        drift - drift.mean(0),
        s.beta,
        mat.mean(0),
        tail.mean(0),
    )
    field.save(dest / "cell.npz")
    m = CellCFM.load(dest / "cell.npz")
    check = audit(m, bg, genes[idx])
    np.savez(
        dest / "paired.npz",
        cost=cost,
        tail=tail,
        source=choose,
        seed=seed,
        control_rows=src,
        target_rows=tgt,
        sizes=sample,
    )
    report = dict(
        seconds=time.perf_counter() - start,
        regularity=check,
        width=len(genes) + 1,
        cost=cost.mean(0).tolist(),
        pairs=len(tasks),
        bytes=(dest / "cell.npz").stat().st_size,
    )
    (dest / "audit.json").write_text(json.dumps(report, indent=2))
    print(panel, report)
    memo.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        build(panel, int(os.getenv("WORKERS", "5")))
