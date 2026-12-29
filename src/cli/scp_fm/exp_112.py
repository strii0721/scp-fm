"""Match regression, instantaneous velocities, secants and endpoint calibration on Pi."""

import json
from functools import partial
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.h1 import groups, load
from src.cli.scp_fm.exp_100 import prep
from src.cli.scp_fm.exp_101 import arms, bank, conditions, job, seeds, tensor
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.sc_fm.nu_condition import partitions
from src.nn.scp_fm.population import PopulationFlow
from src.nn.scp_fm.rho import CountFlow

out = prep.parent / "exp_112"
model_path = out / "model"


def train():
    out.mkdir(parents=True, exist_ok=True)
    p = PopulationFlow.load(prep.parent / "exp_109/mid")
    root = prep.parent / "exp_111"
    assert json.loads((root / "choice.json").read_text())[1] == ["mixture", 1.0]
    assert json.loads((root / "summary.json").read_text())["mixture"]["passed"]
    readout = Hurdle.load(root / "hurdle.npz")
    model = CountFlow(p, readout)
    model.save(model_path)
    model = CountFlow.load(model_path)
    p = model.model
    f = p.flow
    chart = p.chart
    a, v, base = [
        dict(np.load(prep / f"{k}.npz")) for k in ["train", "validation", "base"]
    ]
    z0 = f.coordinates(chart.take(base["z"])) @ f.basis
    z = chart.take(a["z"])
    idx = a["idx"]
    correction = (p.baseline[idx] - a["z"][np.arange(len(idx)), 0, idx])[
        :, None, None
    ] * chart.directions(idx)[:, None, :]
    z1 = (f.coordinates(z[:, 1:] + correction) - f.mean) @ f.basis
    scale = np.sqrt((np.mean(z0**2, 0) + np.mean(z1**2, (0, 1))) / 2).clip(1e-6)
    var0 = np.diag(f.c0) / scale**2
    var1 = np.diag(f.c1) / scale**2
    np.savez(out / "scales.npz", scale=scale, variance0=var0, variance1=var1)
    rng = np.random.default_rng(10119)
    data = load("validation")
    draws = []
    for t, ids in groups("validation").items():
        draws.append(
            [p.codec.encode(data[rng.choice(ids, 128, replace=True)]) for _ in range(8)]
        )
    _, prior = p.prepare(list(v["names"]))

    def target(u):
        return ((f.coordinates(u) - prior[:, None, :] - f.mean) @ f.basis) / scale

    val = target(chart.convert(np.stack(draws)))
    vmean = target(chart.take(v["z"]))[:, 0]
    it = np.stack([s for s, b in partitions(len(idx), "profile")])
    co = conditions(p, idx)
    bank.update(
        var0=tensor(var0),
        var1=tensor(var1),
        x0=tensor(z0 / scale),
        x1=tensor(z1[it] / scale),
        train_cond=co[torch.arange(6)[:, None], it],
        val_cond=conditions(p, v["idx"]).repeat_interleave(8, dim=1),
        val_x=tensor(z0[rng.integers(len(z0), size=8 * len(prior))] / scale),
        val_y=tensor(val),
        val_mu=tensor(vmean),
    )
    with get_context("fork").Pool(10) as pool:
        worker = partial(job, destination=out)
        for row in pool.imap_unordered(worker, [(s, k) for s in seeds for k in arms]):
            print("trained", row)
    print("fit complete")


if __name__ == "__main__":
    torch.set_num_threads(1)
    train()
