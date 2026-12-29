"""Are unobserved fluctuations recoverable as a distribution given the short code?"""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_202 import load, panels, partition, root
from src.cli.scp_fm.exp_202 import out as original
from src.cli.scp_fm.panel_eval import jobs
from src.evaluation.pop_fm.ensemble import crps, energy
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.conditional_draws import Completion

out = root.parent / "exp_208"
settings = {
    "point": ("point", 0.0),
    **{
        f"{s}_{v}": (s, v)
        for s in ("poisson", "normal", "multiplier")
        for v in (0.5, 1.0, 1.5)
    },
}
models = ["m1280", "m2816", "m4320"]
state = {}


def basis_groups(avg):
    return np.array_split(np.argsort(avg, kind="stable"), 4)


def measure(u, truth, y, samples, groups):
    e = energy(samples, truth)
    r = crps(samples, truth)
    mse = np.sum((samples - truth) ** 2, axis=1).mean()
    error = np.sum((samples.mean(0) - truth) ** 2)
    spread = samples.var(0, ddof=1).sum()
    l2 = np.linalg.norm(y - truth)
    v = u.observed(samples - y)
    return np.r_[
        e,
        r.mean(),
        *[r[ix].mean() for ix in groups],
        mse,
        error,
        spread,
        l2 * l2,
        abs(v).max(),
        np.linalg.norm(v, axis=1).mean(),
    ]


def trial(job):
    key, i = job
    m = state["models"][key]
    op = state["prior"][key]
    x = state["cells"][
        state["offset"][i]
        + np.random.default_rng([20810, i]).choice(
            state["sizes"][i], 128, replace=False
        )
    ]
    truth = expression(pad(x)).mean(0, dtype=float)
    z = m.coordinates(m.encode(x))
    ref = m.decode(z, 20811 + i)
    u = m.targets(z)[0][: len(m.genes)]
    samples = np.arange(6) + 20812 + 6 * i
    rows = []
    for name, (style, level) in settings.items():
        if name == "point":
            values = np.broadcast_to(u, (6, len(u)))
        else:
            values = op.draw(u, style, samples, level, ref)
            if i == state["first"] and style != "poisson" and level == 1:
                delta = op.innovations(u, style, samples, ref)
                np.testing.assert_allclose(
                    values - u, -op.symmetric(u, -delta), atol=1e-9
                )
        rows.append(measure(op, truth, u, values, state["groups"]))
    return job, np.stack(rows)


def fit(panel, workers):
    dest = out / panel
    dest.mkdir(exist_ok=True, parents=True)
    _, cells, idx, sizes, genes = partition(panel, "train", True)
    ids = np.random.default_rng(20800).choice(
        np.flatnonzero(sizes >= 128), 24, replace=False
    )
    nets = {k: load(k, original / panel) for k in models}
    prior = {}
    controls = np.load(root / panel / "training.npz")["controls"]
    for k, m in nets.items():
        np.testing.assert_array_equal(m.genes, genes)
        op = Completion.fit(m, dict(controls=controls))
        op.prior.save(dest / f"{k}.npz")
        _ = op.adjustment, op.directions
        prior[k] = op
    state.update(
        prior=prior,
        models=nets,
        cells=cells,
        offset=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
        groups=basis_groups(op.prior.baseline),
        first=ids[0],
    )
    tasks = [(k, i) for i in ids for k in models]
    with get_context("fork").Pool(workers) as pool:
        results = dict(jobs(pool, trial, tasks))
    v = np.stack([results[j] for j in tasks]).reshape(
        len(ids), len(models), len(settings), 12
    )
    assert np.isfinite(v).all()
    np.savez(
        dest / "scores.npz",
        values=v,
        arms=list(settings),
        keys=models,
        names=genes[idx[ids]],
    )
    a = v.mean(0)
    ratio = a / a[:, 0:1].clip(1.0e-10)
    print(
        panel, "energy", ratio[..., 0].round(4), "max violation", v[..., 10].max((0, 1))
    )
    state.clear()
    return np.stack([ratio[..., 0], ratio[..., 1], ratio[..., 2:6].mean(-1)], -1)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    v = np.stack([fit(s, int(os.getenv("WORKERS", 4))) for s in ["H1", *panels]])
    grades = v.mean((0, 1, 3))
    report = dict(
        keys=models,
        arms=list(settings),
        score=grades.tolist(),
        all_scores=v.tolist(),
        chosen=list(settings)[np.argmin(grades)],
    )
    print(report["chosen"], report["score"])
    (out / "decision.json").write_text(json.dumps(report, indent=2))
