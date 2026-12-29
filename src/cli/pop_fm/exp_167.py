"""Choose integer refinement only on training-condition samples."""

import json
import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import load, root
from src.cli.pop_fm.exp_161 import out as base
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import score
from src.cli.scp_fm.panel_eval import aux, describe, jobs
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import encode
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.marginal import refine

out = root.parent / "exp_167"
settings = {
    "base": None,
    "positive": dict(positive=True),
    "mean": dict(detection=0.0, second=0.0),
    "joint_1": dict(displacement=1.0),
    "joint_16": dict(displacement=16.0),
    "joint_128": dict(displacement=128.0),
    "joint_16x2": dict(displacement=16.0, passes=2),
}
memo = {}


def job(i):
    m = memo["model"]
    a = memo["cells"][
        memo["edges"][i]
        + np.random.default_rng([16721, i]).choice(memo["sizes"][i], 128, replace=False)
    ]
    seed = 16727 + i
    b = m.field.codec.model.codec.basis
    stats = memo["stats"]
    ref = describe(a, stats)
    z = m.coordinates(m.encode(a))
    goal = m.lift(z)[0]
    y = m.decode(z, seed, strength=0.1)
    v = []
    g = len(b.center)
    for flags in memo["config"].values():
        tic = time.perf_counter()
        if flags is None:
            u = y
            fraction = 1.0
            moves = 0
        else:
            u, t, k = refine(y, b.axes, goal, seed, **flags)
            assert u.min() >= 0 and np.all(np.diff(t) <= 0)
            np.testing.assert_array_equal(u.sum(1), y.sum(1))
            fraction = t[-1] / max(t[0], 1e-12)
            moves = k.sum()
        seconds = time.perf_counter() - tic
        pred = describe(u, stats)
        data = pad(u)
        pc = b.projected(data)
        z1 = m.coordinates(m.encode(u))
        diff = (encode(data)[: 3 * g] - goal[: 3 * g]).reshape(3, g)
        v.append(
            np.r_[
                score(pred, ref),
                aux(pred, ref),
                np.linalg.norm(z1 - z),
                pc.var(0).sum(),
                np.linalg.norm(diff, axis=1),
                fraction,
                moves,
                seconds,
                memo["supplement"](y, pred, ref, b, stats)
                if memo["supplement"]
                else np.empty(0),
            ]
        )
    return i, np.stack(v)


def trial(panel, workers, *, config=settings, dest=out, supplement=None):
    d = dest / panel
    d.mkdir(parents=True, exist_ok=True)
    _, x, idx, sizes, genes = partition(panel, "train", True)
    valid = np.flatnonzero(sizes >= 128)
    tasks = np.sort(
        np.random.default_rng(16719).choice(valid, min(len(valid), 32), replace=False)
    )
    memo.update(
        config=config,
        supplement=supplement,
        model=load("comp5158", base / panel),
        cells=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        stats=dict(np.load(root / panel / "statistics.npz")),
    )
    with get_context("fork").Pool(workers) as pool:
        table = dict(jobs(pool, job, tasks))
    data = np.stack([table[i] for i in tasks])
    assert np.isfinite(data).all()
    np.savez(d / "train.npz", values=data, arms=list(config), names=genes[idx[tasks]])
    print(panel, data.mean(0)[:, [1, 2, 3, 4, 5, 16, 17, 21, 22, 23]].round(5))
    memo.clear()
    return data.mean(0)


def choose(a):
    ratios = a / np.maximum(a[:, :1], 1e-12)
    valid = (
        (ratios[:, :, 17] >= 0.95)
        & (ratios[:, :, 17] <= 1.05)
        & (ratios[:, :, 1] <= 1.02)
        & (ratios[:, :, 5] <= 1.02)
    )
    val = ratios[:, :, [2, 3, 4, 16]].mean((0, 2))
    selected = np.argmin(np.where(valid.all(0), val, np.inf))
    return dict(
        choice=list(settings)[selected],
        configuration=settings[list(settings)[selected]],
        arms=list(settings),
        values=val.tolist(),
        valid=valid.tolist(),
        focus=ratios[:, :, [1, 5, 17]].tolist(),
    )


if __name__ == "__main__":
    results = choose(
        np.stack([trial(q, int(os.getenv("WORKERS", 6))) for q in ["H1", *panels]])
    )
    (out / "choice.json").write_text(json.dumps(results, indent=2))
    print(results["choice"], results["values"], results["valid"])
