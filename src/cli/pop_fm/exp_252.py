"""Measure per-cell integer feedback in the same random experiments as 250."""

import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_250 import (
    describe,
    draw_noise,
    inputs,
    jobs,
    keys,
    memo,
    metric,
    screens,
)
from src.cli.pop_fm.exp_250 import out as parent
from src.nn.pop_fm.beta.compact.cell_scores import values
from src.nn.pop_fm.beta.compact.independent import Distribution

out = parent.parent / "exp_252"
styles = [
    ("normal_align", False, False),
    ("flow_align", True, False),
    ("normal_carry", False, True),
    ("flow_carry", True, True),
]
repeat = [0, 1, 3, 6]
arms = [k + "_" + str(i) for k, _, _ in styles for i in repeat]
extra = "head_rms tail_rms det_rms depth_det_target depth_det_real slope_head slope_tail".split()


def compare(y, s, sc):
    d = (y - s) / sc
    z = (s - s.mean(0)) / sc

    def rms(v):
        return np.sqrt((v * v).mean())

    def corr(x):
        return np.corrcoef(x.T)[0, 1]

    def slope(a, b):
        return 1 + (a * b).sum() / (b * b).sum()

    return np.array(
        [
            rms(d[:, 2:9]),
            rms(d[:, 9:]),
            rms(d[:, 1]),
            corr(s[:, :2]),
            corr(y[:, :2]),
            slope(d[:, 2:9], z[:, 2:9]),
            slope(d[:, 9:], z[:, 9:]),
        ]
    )


def job(task):
    i, j = task
    m, net, stats, table = [memo[k] for k in ("m", "net", "stats", "table")]
    a = memo["x"][memo["ix"][i, j]]
    seed = 25010 + 4 * i + 2 * j
    z = m.coordinates(m.encode(a))
    u = describe(a, stats)
    noise = draw_noise(len(a), a.shape[1], seed)
    sc = net.scale.numpy()
    v = []
    for k, flow, carry in styles:
        d = Distribution.of(m, net, z, use_flow=flow, align=True, carry=carry)
        for rep, (y, s) in enumerate(d.path(noise, table, steps=max(repeat))):
            if rep not in repeat:
                continue
            h = values(m.codec.basis, y)
            v.append(np.r_[metric(y, u, stats), compare(h, s, sc)])
            if rep == max(repeat) and i == 0 and j == 0:
                other = draw_noise(len(a), a.shape[1], seed + 1)
                for x, t in zip(noise, other, strict=True):
                    t[:10] = x[:10]
                np.testing.assert_array_equal(
                    d.counts(other, table, steps=rep)[:10], y[:10]
                )
    return task, np.asarray(v)


def run(panel, workers):
    path = out / (panel + ".npz")
    if path.exists():
        return
    idx = inputs(panel)
    v = np.empty((len(idx), 2, len(arms), len(keys + extra)))
    with get_context("fork").Pool(workers) as pool:
        for k, x in jobs(pool, job, list(np.ndindex(len(idx), 2))):
            v[k] = x
    assert np.isfinite(v).all()
    old = np.load(parent / (panel + ".npz"))
    np.testing.assert_array_equal(idx, old["idx"])
    for k in ("normal_align", "flow_align"):
        np.testing.assert_allclose(
            v[:, :, arms.index(k + "_0"), : len(keys)],
            old["values"][:, :, list(old["arms"]).index(k)],
            atol=1e-9,
        )
    np.savez(path, values=v, keys=keys + extra, arms=arms, idx=idx)
    print(panel, flush=True)
    print(v.mean((0, 1))[:, [0, 1, 5, 13, 18, 19, -2, -1]].round(4), flush=True)
    memo.clear()


if __name__ == "__main__":
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    for panel in sys.argv[1:] or screens:
        run(panel, int(os.getenv("WORKERS", 5)))
    print("checked guided readout")
