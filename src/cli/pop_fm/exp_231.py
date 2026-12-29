"""Measure whether box feasibility improves a received mean in practice."""

import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_216 import bank, forecast, keys, load, panels
from src.nn.pop_fm.beta.compact.feasible_mean import MeanBox

out = bank.parent / "exp_231"
methods = ["physical", "dykstra", "standard", "weighted_dykstra"]
metrics = ["sse", "direct", "observation", "gap", "lower", "motion", "negative"]
steps = (0, 1, 4, 16)


def run(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    f = np.load(bank / panel / "validation.npz")
    idx, names = f["idx"], f["names"]
    raw = f["target"][:, :2]
    source = f["source"][:, :2]
    result = np.empty(
        (len(idx), len(keys), 2, len(methods), len(steps), 2, len(metrics))
    )
    timing = np.empty((len(keys), 2, len(methods), len(steps)))
    for j, k in enumerate(keys):
        m = load(k, panel)
        b = m.field.codec.model.codec
        g = len(b.avg)
        x = raw[..., :g].astype(float)
        z = b.combine(x, raw[..., g : g + 1226])
        pred = forecast(m, source, names)
        projectors = [MeanBox(b), MeanBox(b, True)]
        for role, w in enumerate((z, pred)):
            u = b.restore_mean(w, clip=False)
            clip = u.clip(0, 9.211)
            for i, name in enumerate(methods):
                op = projectors[i // 2]
                it = op.runs(u, steps, bool(i % 2))
                for a, num in enumerate(steps):
                    tic = time.perf_counter()
                    cur, y = next(it)
                    timing[j, role, i, a] = (time.perf_counter() - tic) / (2 * len(idx))
                    assert cur == num
                    if cur == 0:
                        np.testing.assert_allclose(y, clip, atol=1e-7)
                    e = y - x
                    sq = np.square(e).sum(-1)
                    direct = abs(e[np.arange(len(idx)), :, idx])
                    obs = abs(
                        b.combine(y, w[..., b.depth_index :])[..., : b.depth_index]
                        - w[..., : b.depth_index]
                    ).max(-1)
                    gap = np.linalg.norm(projectors[0].space.project(y - u), axis=-1)
                    lb = op.lower_bound(u, y)
                    motion = np.linalg.norm(y - clip, axis=-1)
                    neg = (u < 0).sum(-1)
                    result[:, j, role, i, a] = np.stack(
                        [sq, direct, obs, gap, lb, motion, neg], -1
                    )
                if not role and not i:
                    diff = np.diff(result[:, j, role, i, :, :, 0], axis=1)
                    assert diff.max() < 2e-5
                print(
                    panel,
                    k,
                    role,
                    name,
                    result[:, j, role, i, -1].mean((0, 1)).round(6),
                    flush=True,
                )
    assert np.isfinite(result).all()
    np.savez(
        d / "box.npz",
        values=result,
        timing=timing,
        names=names,
        idx=idx,
        keys=keys,
        methods=methods,
        steps=steps,
        roles=["known", "forecast"],
        metrics=metrics,
    )


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        pool.map(run, ["H1", *panels])
