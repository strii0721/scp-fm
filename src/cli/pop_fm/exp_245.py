"""Noise-to-cell CFM with disjoint internal target groups and three condition maps."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_244 import out as src
from src.cli.pop_fm.exp_244 import screens
from src.nn.pop_fm.beta.compact.cell_flow import MODES, CellFlow, tensor

out = src.parent / "exp_245"


def batch(data, draws, stream, n=32, k=12):
    g = draws[torch.randint(len(draws), (n,), generator=stream)]
    j = torch.randint(128, (n, k), generator=stream)
    select = data["rows"][g[:, None], j]
    x = data["cells"][select]
    h, mean, sd = [data[key][g] for key in ("h", "mean", "sd")]
    return (
        x,
        h,
        mean,
        sd,
        torch.randn(x.shape, generator=stream),
        torch.rand((n, k, 1), generator=stream),
    )


def error(model, b):
    truth, h, m, s, x, t = b
    direction = model.standardize(truth, m, s) - x
    z = x + t * direction
    loss = (model(z, t, model.context(h)) - direction).square()
    return loss.mean((0, 1))


@torch.no_grad()
def held(net, data, dev):
    stream = torch.Generator().manual_seed(24504)
    return torch.stack([error(net, batch(data, dev, stream)) for _ in range(80)]).mean(
        0
    )


def train(task):
    panel, mode = task
    d = out / panel / mode
    d.mkdir(parents=True, exist_ok=True)
    if (d / "fit.json").is_file():
        return
    tic = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(24500)
    f = np.load(src / panel / "examples.npz")
    pool = torch.from_numpy(np.flatnonzero(~f["tune"]))
    dev = torch.from_numpy(np.flatnonzero(f["tune"]))
    data = {k: tensor(f[k]) for k in ("cells", "h", "mean", "sd")}
    data["rows"] = torch.from_numpy(f["rows"].astype(np.int64))
    h = data["h"][pool]
    net = CellFlow(
        mode, f["center"], f["scale"], h.mean(0), h.std(0).clamp_min(1e-6), f["matrix"]
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0018, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000, eta_min=8e-5)
    generator = torch.Generator().manual_seed(24502)
    init = held(net, data, dev)
    best = np.inf
    log = []
    train = []
    for step in range(1, 4001):
        loss = error(net, batch(data, pool, generator)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        train.append(float(loss.detach()))
        if step % 500 == 0:
            v = held(net, data, dev)
            score = float(v.mean())
            log.append([step, float(np.mean(train)), score, v.tolist()])
            train.clear()
            if score < best:
                best = score
                selected = step
                net.save(d / "flow.pt")
            print(
                panel,
                mode,
                step,
                round(score, 6),
                round(time.perf_counter() - tic, 2),
                flush=True,
            )
    check = CellFlow.load(d / "flow.pt")
    val = held(check, data, dev)
    assert abs(float(val.mean()) - best) < 1e-7
    info = dict(
        mode=mode,
        panel=panel,
        initial=init.tolist(),
        history=log,
        selected=selected,
        best=best,
        train=len(pool),
        held=len(dev),
        seed=24500,
        parameters=sum(p.numel() for p in net.parameters()),
        seconds=time.perf_counter() - tic,
    )
    (d / "fit.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    tasks = [(p, k) for p in (sys.argv[1:] or screens) for k in MODES]
    with get_context("fork").Pool(
        int(os.environ.get("WORKERS", 3)), maxtasksperchild=1
    ) as pool:
        pool.map(train, tasks, chunksize=1)
    print("all trained")
