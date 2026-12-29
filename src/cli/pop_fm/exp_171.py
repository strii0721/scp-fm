"""Distinguish coherence, budget and support failures at matched gene coverage."""

import json
import os
import sys
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_138 import dot_ratio, root
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.panel_eval import jobs
from src.nn.pop_fm.beta.compact.frames import Framed, coherence, smooth_frame
from src.nn.pop_fm.beta.allocation.allocation import RANKS, Allocated, allocation, loss_table
from src.nn.pop_fm.beta.sparse import frame
from src.nn.scp_fm.chi import LocalFlow

out = root.parent / "exp_171"
memo = {}
budgets = [1792, 2560, 3264, 3712, 4320]
variants = [
    "variance",
    "walsh",
    "smooth",
    "walsh_revised",
    "smooth_revised",
    "balanced",
    "typical",
    "linear",
]
fields = [
    "observed",
    "repeat",
    "direct",
    "direct_abs90",
    "direct_worst",
    "other",
    "retained",
    "single",
    "pair",
    "four",
    "spill",
    "projected",
    "cover",
    "direct_covered",
]


def stress(b, controls):
    g = len(b.avg)
    rng = np.random.default_rng(17110)
    x = controls[rng.integers(len(controls), size=192), :g].copy()
    v = np.argsort(-b.avg)
    parts = np.array_split(v, 8)
    # Two high and two lower abundance strata on average. Fixed rows across arms.
    groups = []
    for n in (1, 2, 4):
        rows = []
        for i in range(64):
            a = np.concatenate([parts[i % 4], parts[4 + i % 4]])
            ids = rng.choice(a, n, replace=False)
            rows.append(ids)
            j = len(groups) * 64 + i
            x[j, ids] *= rng.choice([0.08, 0.4, 1.8], n, p=[0.5, 0.25, 0.25])
        groups.append(np.stack(rows))
    return x, groups


def make(b, cost, alt, width, method):
    if method == "variance":
        # Exact residuals at the highest-variance genes; no borrowed target labels.
        ranks = np.zeros(len(cost), int)
        ranks[: width // 64] = 64
        c = Allocated.build(b, "blend", ranks)
        return replace(
            c,
            # A direct-coordinate comparator has no partial frame, so its
            # exact prefix includes the remainder of a non-64-aligned budget.
            exact=width,
            split=width,
            limit=width,
            order=np.r_[
                np.argsort(-b.noise, kind="stable"),
                np.arange(len(b.noise), len(b.order)),
            ],
        )
    table = cost if method in ("walsh", "linear", "smooth") else alt
    trade = {"balanced": 0.55, "typical": 0.15}.get(method, 0.9)
    ranks = allocation(table, width, trade)
    c = replace(
        Allocated.build(b, "blend", ranks),
        strategy="linear" if method == "linear" else "pair",
    )
    return (
        Framed.convert(c)
        if method in ("smooth", "smooth_revised", "balanced", "typical")
        else c
    )


def assess(c, x, second, targets, support):
    n = len(targets)
    z = c.combine(x, np.zeros((len(x), c.width - c.depth_index), "f"))
    y = c.restore_mean(z)
    err = y - x
    rows = np.arange(n)
    direct = err[rows, targets].copy()

    def rms(a):
        return np.sqrt(np.mean(a * a))

    def norm(a):
        return np.linalg.norm(a, axis=1).mean()

    off = err[:n].copy()
    off[rows, targets] = 0
    tested = err[n:].copy()
    stress = []
    for j, ix in enumerate(support):
        columns = (np.arange(len(ix))[:, None] + j * len(ix), ix)
        stress.append(rms(tested[columns]))
        tested[columns] = 0.0
    covered = np.isin(targets, c.order[: c.limit])
    return np.array(
        [
            norm(err[:n]),
            norm(y[:n] - second),
            rms(direct),
            np.quantile(abs(direct), 0.90),
            np.max(abs(direct)),
            norm(off),
            dot_ratio(y[:n] - c.avg, x[:n] - c.avg, second - c.avg, targets),
            *stress,
            rms(tested),
            norm(err[:n] @ c.directions),
            c.limit,
            covered.mean(),
        ]
    ), np.stack(
        [
            direct,
            covered,
            np.linalg.norm(off, axis=1),
            x[rows, targets],
            c.avg[targets],
        ],
        axis=1,
    )


def job(task):
    budget, method = task
    b = make(memo["b"], memo["cost"], memo["alt"], budget, method)
    assert b.n_mean == budget + b.extra.shape[1]
    return task, assess(b, memo["input"], memo["second"], memo["idx"], memo["support"])


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    u = LocalFlow.load(root / panel / "model")
    b = u.field.codec.model.codec
    train = np.load(root / panel / "training.npz")
    g = len(b.avg)
    controls = train["controls"]
    cost = np.load(root.parent / "exp_141" / panel / "table.npy")
    alt = loss_table(b, controls, "blend", operator=smooth_frame)
    np.save(d / "smooth.npy", alt)
    idx = u.field.codec.model.train["idx"]
    x, support = stress(b, controls)
    t = train["full"][:, :3, :g]
    memo.update(
        b=b,
        cost=cost,
        alt=alt,
        input=np.vstack([t[:, 1], x]),
        idx=idx,
        support=support,
        second=t[:, 2],
    )
    tasks = [(w, v) for w in budgets for v in variants]
    with get_context("fork").Pool(workers) as pool:
        result = dict(jobs(pool, job, tasks))
    values = np.stack([result[k][0] for k in tasks]).reshape(
        len(budgets), len(variants), -1
    )
    failure = np.stack([result[k][1] for k in tasks]).reshape(
        len(budgets), len(variants), len(idx), -1
    )
    assert np.isfinite(values).all() and np.isfinite(failure).all()
    np.savez(
        d / "study.npz",
        values=values,
        budgets=budgets,
        variants=variants,
        fields=fields,
        failures=failure,
        targets=idx,
        names=u.genes[idx],
    )
    print(panel, values[:, :, [0, 2, 6, 7, 10, 13]].round(5))
    memo.clear()


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    a = []
    for k in RANKS[1:-1]:
        orig = frame(int(k), 14002, 64)
        u = smooth_frame(int(k))
        a.append(
            [
                int(k),
                *map(
                    float,
                    [
                        coherence(orig).max(),
                        coherence(u).max(),
                        abs(u @ u.T - np.eye(k)).max(),
                        abs((u * u).sum(0) - k / 64).max(),
                    ],
                ),
            ]
        )
    (out / "frames.json").write_text(json.dumps(a, indent=2))
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", 5)))
