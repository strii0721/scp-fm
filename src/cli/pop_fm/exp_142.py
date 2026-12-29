"""Mechanistic comparison at fixed code, followed by an independent validation audit."""

import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_140 import root
from src.cli.pop_fm.score_138 import check, collect, metrics
from src.cli.pop_fm.score_140 import collision
from src.nn.pop_fm.beta.allocation.pairs import recover_pairs
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_142"
memo = {}
tasks = [
    (width, s, orth)
    for width in ["5k", "mid"]
    for s in ["posterior", "multi", "pair", "boosted_pair"]
    for orth in [False, True]
]


def changes(w, c):
    rng = np.random.default_rng(14200)
    g = len(w.avg)
    order = w.order[: g // 64 * 64].reshape(-1, 64)
    m = w.avg[order].mean(1)
    pool = order[(m >= 0.04) & (m < 0.9)]
    x = c[:72, :g]
    ps = [rng.choice(len(pool), 4, replace=False) for _ in x]
    js = np.stack([[rng.choice(pool[j]) for j in a] for a in ps])
    rows = np.arange(len(x))[:, None]
    errors = []
    for d in [[1] * 4, [0.08] * 4, [2] * 4, [0.08, 2, 0.3, 1.4]]:
        u = x.copy()
        u[rows, js] *= np.array(d)
        z = w.combine(u, np.zeros((len(x), w.width - w.depth_index)))
        y = w.restore_mean(z)
        e = y - u
        tgt = e[rows, js]
        e[rows, js] = 0
        errors.append(
            [
                np.sqrt((tgt * tgt).mean()),
                np.linalg.norm(e, axis=1).mean(),
                np.mean((abs(e) > 0.1).sum(1)),
            ]
        )
    return errors


def run(task):
    width, method, ortho = task
    w = replace(memo[width], strategy=method, enforce=ortho)
    tic = time.perf_counter()
    if "validation" in memo:
        s, d = check(w, *memo["validation"])
        return s, d, time.perf_counter() - tic
    return (
        collision(w, memo["train"]),
        changes(w, memo["train"]),
        time.perf_counter() - tic,
    )


def audit(w, c):
    # Compare exact enumeration with the screen without allocating a full data tensor.
    rng = np.random.default_rng(14208)
    rows = []
    for lo, hi, op in w.sections:
        q = w.order[lo:hi]
        if not len(op):
            continue
        genes = rng.choice(q.reshape(-1, 64), size=120)
        base = w.avg[genes] / w.noise[genes]
        x = (c[np.arange(len(genes))[:, None], genes] - w.avg[genes]) / w.noise[genes]
        ix = rng.integers(64, size=len(x))
        k = np.arange(len(x))
        x[k, ix] = np.where(k % 2 == 0, x[k, ix], -0.9 * base[k, ix])
        y = x @ op.T
        est = recover_pairs(y, op, base)
        exact = recover_pairs(y, op, base, threshold=0)
        np.testing.assert_allclose(est @ op.T, y, atol=1e-8)
        rows.append(
            [
                len(op),
                np.mean(np.max(abs(y @ op) * np.sqrt(64 / len(op)), axis=1) >= 3.8),
                np.sqrt(np.mean((est - exact) ** 2)),
                np.max(abs(est - exact)),
            ]
        )
    return rows


def main():
    out.mkdir(exist_ok=True, parents=True)
    for k in ["5k", "mid"]:
        memo[k] = AllocatedFlow.load(
            root.parent / "exp_141/H1" / k
        ).field.codec.model.codec
    validate = "validation" in sys.argv
    if validate:
        memo["validation"] = collect("H1")
    else:
        memo["train"] = np.load(root / "H1/training.npz")["controls"]
        (out / "screen.json").write_text(
            json.dumps(audit(memo["mid"], memo["train"]), indent=2)
        )
    result = []
    with get_context("fork").Pool(int(os.getenv("WORKERS", "4"))) as pool:
        for t, x in zip(tasks, pool.imap(run, tasks), strict=True):
            result.append(x)
            if validate:
                v = x[0].mean((0, 1, 2))
                v[2] = np.sqrt(v[2])
                print(
                    t,
                    v[[0, 1, 2, 4, 9]].round(6),
                    round(x[1].mean(), 5),
                    round(x[2], 2),
                )
            else:
                print(
                    t,
                    x[0][5:8, 2].round(4),
                    np.array(x[1])[:, 0].round(4),
                    round(x[2], 2),
                )
    a, b, c = [np.stack(v) for v in zip(*result, strict=True)]
    if validate:
        np.savez(
            out / "validation.npz",
            arms=tasks,
            metrics=metrics,
            values=a,
            dot=b,
            time=c,
            idx=memo["validation"][0],
        )
    else:
        np.savez(out / "stress.npz", arms=tasks, same=a, separate=b, time=c)


if __name__ == "__main__":
    main()
