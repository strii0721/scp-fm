"""Conditional CFM, secant and calibration on identical fresh 5860D draws."""

import copy
import json
import math
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from src.cli.scp_fm.draw_129 import out
from src.nn.sc_fm.beta import mmd, secant_loss
from src.nn.sc_fm.joint import JointVelocity, tensor, training_prediction
from src.nn.scp_fm.phi import Phi

bank = {}
config = json.loads(Path("configs/experiments/exp_129.yaml").read_text())


def prepare():
    m = Phi.load(out.parent / "exp_128/root_fixed")
    a = np.load(out / "draws.npz")
    tr = list(a["train_names"])
    va = list(a["validation_names"])
    np.testing.assert_array_equal(m.genes[m.codec.model.train["idx"]], tr)
    assert not set(tr) & set(va)
    h = training_prediction(m)
    _, d = m.prepare(tr)
    hc, dc = m.prepare(va)
    u = h @ m.basis
    scale = np.sqrt((u * u).mean(0)).clip(1e-6)
    np.save(out / "scale.npy", scale)
    units = math.sqrt(m.width)
    z0 = tensor(a["ntc"].reshape(-1, m.width) * units)
    z1 = tensor((a["train"] - (h + d + m.mean)[:, None]) * units)
    src = tensor(a["held"] * units)
    ref = tensor((a["validation"] - (hc + dc + m.mean)[:, None]) * units)
    c0 = z0.var(0)
    c1 = z1.var(1).mean(0)
    bank.update(
        z0=z0,
        z1=z1,
        c=tensor(u / scale),
        v0=0.75 * c0 + 0.25 * c1,
        v1=0.75 * c1 + 0.25 * c0,
        src=src,
        ref=ref,
        co=tensor((hc @ m.basis) / scale),
    )
    print("prepared", z0.shape, z1.shape, ref.shape)


def energy(x, y):
    # U-statistic for each condition, then equal weights over target genes.
    n = x.shape[1]
    base = torch.cdist(x, x) + torch.cdist(y, y)
    base = (base.sum((-1, -2)) - base.diagonal(dim1=-2, dim2=-1).sum(-1)) / (
        n * (n - 1)
    )
    return (2 * torch.cdist(x, y).mean((-1, -2)) - base) / math.sqrt(x.shape[-1])


@torch.no_grad()
def validation(model):
    a = bank["src"]
    d = bank["co"].repeat_interleave(a.shape[1], dim=0)
    pred = model.integrate(a.flatten(0, 1), d, "mid", steps=8).view_as(a)
    ref = bank["ref"]
    e = energy(pred, ref)
    return [
        float(e.mean()),
        float((pred.mean(1) - ref.mean(1)).square().mean()),
        float(pred.var(1).mean() / ref.var(1).mean()),
    ]


@torch.no_grad()
def accuracy(model):
    src = bank["src"][:, 0].contiguous()
    c = bank["co"]
    y = model.integrate(src, c, "mid", 128)
    tests = {}
    for name, mode, n in [
        ("tangent", "tangent", 1),
        ("secant", "one", 1),
        ("mid16", "mid", 16),
        ("mid64", "mid", 64),
    ]:
        v = model.integrate(src, c, mode, n)
        err = (v - y).square().mean(-1).sqrt()
        tests[name] = [float(err.mean()), float(err.max())]
    return tests


def fit(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m = JointVelocity(bank["v0"], bank["v1"])
    teacher = copy.deepcopy(m).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        m.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    g = torch.Generator().manual_seed(seed + 12911)
    n = config["batch_groups"]
    r = config["draws_per_group"]
    ss = (n * r, 1)
    best = math.inf
    hist = []

    def ints(k, shape):
        return torch.randint(k, shape, generator=g)

    def uniform():
        return torch.rand(ss, generator=g)

    begin = time.monotonic()
    for step in range(1, config["steps"] + 1):
        i = ints(len(bank["c"]), (n,)).repeat_interleave(r)
        x = bank["z0"][ints(len(bank["z0"]), (n * r,))]
        y = bank["z1"][i, ints(bank["z1"].shape[1], (n * r,))]
        c = bank["c"][i]
        t = uniform() * (uniform() > 0.10)
        zero = torch.zeros_like(t)
        h = 2.0 ** (-1 - ints(4, ss).float())
        a = uniform() * (1 - 2 * h) * (uniform() > 0.10)
        v = m(torch.lerp(x, y, t), t, zero, c)
        main = (v - (y - x)).square().mean()
        loss = main
        if mode != "cfm" and step > config["warmup"]:
            loss = loss + config["secant"] * secant_loss(m, teacher, x, y, c, a, h)
            if mode == "cal":
                pred = x + m(x, zero, torch.ones_like(zero), c)
                loss = loss + config["calibration"] * mmd(
                    pred.view(n, r, -1), y.view(n, r, -1)
                )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if mode != "cfm":
            with torch.no_grad():
                for p, q in zip(teacher.parameters(), m.parameters(), strict=True):
                    p.lerp_(q, 1 - config["ema"])
        if step % config["checkpoint_every"] == 0:
            scores = validation(m)
            hist.append([step, *scores, float(main.detach()), float(loss.detach())])
            if step > config["warmup"] and scores[0] < best:
                best = scores[0]
                chosen = step
                saved = copy.deepcopy(m.state_dict())
    m.load_state_dict(saved)
    audit = accuracy(m)
    info = dict(
        mode=mode,
        seed=seed,
        step=chosen,
        best=best,
        history=hist,
        parameters=sum(p.numel() for p in m.parameters()),
        approximation=audit,
        seconds=time.monotonic() - begin,
    )
    p = out / f"{mode}_{seed}"
    p.with_suffix(".json").write_text(json.dumps(info, indent=2))
    torch.save(saved, p.with_suffix(".pt"))
    return mode, seed, chosen, best, audit, info["seconds"]


def main():
    torch.set_num_threads(1)
    prepare()
    jobs = [(k, s) for s in config["training_seeds"] for k in config["models"]]
    with get_context("fork").Pool(
        min(len(jobs), int(os.getenv("WORKERS", "6")))
    ) as pool:
        for row in pool.imap_unordered(fit, jobs):
            print("fitted", row)
    print("complete")


if __name__ == "__main__":
    main()
