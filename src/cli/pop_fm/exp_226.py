"""Cross-fit extra mean measurements avoiding repeated directions."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_211 import load, panels, root
from src.nn.pop_fm.beta.compact.coverage import (
    contrasts,
    designs,
    fit_basis,
    losses,
    shared_mean,
)
from src.nn.pop_fm.beta.compact.row_space import RowSpace
from src.nn.scp_fm.fit_population import measurements

out = root.parent / "exp_226"
widths = [1280, 2816, 4320]
arms = list(designs)


def run(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    m = load("m2816", panel)
    b = m.field.codec.model.codec
    idx = m.field.codec.model.train["idx"]
    tr = np.load(root / panel / "training.npz")
    raw = tr["full"][:, :5]
    ctrl = tr["controls"][:256]
    cost = np.load(root.parent / "exp_195" / panel / "cost_16.npy")
    values = np.empty((len(idx), len(widths), len(arms), 5))
    stats = np.empty((len(widths), len(arms), 3, 4))
    folds = np.empty(len(idx), int)
    for fold, held in enumerate(
        np.array_split(np.random.default_rng(21500).permutation(len(idx)), 3)
    ):
        fit = np.setdiff1d(np.arange(len(idx)), held)
        folds[held] = fold
        train = raw[fit]
        obs = contrasts(b, raw[held], idx[held], shared_mean(b, train, idx[fit]))
        for i, width in enumerate(widths):
            for j, (key, (start, rank, _)) in enumerate(designs.items()):
                codec = measurements(b, cost, width + 16 - start - rank)
                c = fit_basis(codec, train, idx[fit], ctrl, key)
                space = RowSpace(c)
                if space.rank != width + 64 or c.depth_index != space.rank:
                    raise AssertionError((panel, key, space.rank, width, c.depth_index))
                values[held, i, j] = losses(space, obs)
                u = c.directions
                stats[i, j, fold] = [
                    space.rank,
                    c.extra.size,
                    abs(u.T @ u - np.eye(u.shape[1])).max(),
                    c.exact,
                ]
            print(
                panel, fold, width, values[held, i, :, 1].mean(0).round(4), flush=True
            )
    assert np.isfinite(values).all()
    np.savez(
        d / "cv.npz",
        values=values,
        stats=stats,
        idx=idx,
        folds=folds,
        arms=arms,
        widths=widths,
        metrics=["all", "specific", "direct", "repeat0", "repeat1"],
    )
    s = values.mean(0)
    a = np.stack((s[:, :, 1], s[:, :, 3:].mean(-1)), axis=-1)
    return a / a[:, :1]


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        v = np.stack(pool.map(run, ["H1", *panels]))
    r = v.mean((0, 1))
    selected = arms[r.mean(1).argmin()]
    report = dict(arms=arms, ratios=r.tolist(), selected=selected)
    print(report)
    (out / "decision.json").write_text(json.dumps(report, indent=2))
