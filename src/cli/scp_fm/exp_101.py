"""Matched CFM, secant, MMD and regression ablation in 64 active directions."""

import copy
import json
import math
import os
import time
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.h1 import groups, load
from src.cli.scp_fm.exp_100 import out as trained
from src.cli.scp_fm.exp_100 import prep
from src.nn.sc_fm.beta import Velocity, mmd, secant_loss
from src.nn.sc_fm.nu_condition import features, partitions
from src.nn.scp_fm.nu import Predictor

initial = trained.parent / "exp_101"
original = os.environ.get("WARMUP_CHECKPOINT") == "1"
out = initial if original else initial / "eligible"
arms = ["reg", "cfm", "sec", "cal"]
seeds = [17, 43, 89]
bank = {}


def tensor(x):
    return torch.from_numpy(np.array(x, dtype="f"))


def conditions(p, idx):
    d = p.train
    return tensor(
        [
            features(d["control"], d["profiles"], idx, b, "profile") * np.sqrt(len(b))
            for a, b in partitions(len(d["idx"]), "profile")
        ]
    )


def prepare():
    p = Predictor.load(trained)
    f = p.flow
    c = p.codec
    a, v, base = [
        dict(np.load(prep / f"{k}.npz")) for k in ["train", "validation", "base"]
    ]
    mu = f.mean @ f.basis
    z0 = f.coordinates(c.take(base["z"])) @ f.basis
    index = np.full(len(p.genes), -1)
    index[c.indices] = np.arange(len(c.indices))

    def mask(x, idx):
        u = index[idx]
        ok = np.flatnonzero(u >= 0)
        x[ok, :, u[ok]] = f.raw(f.mean)[u[ok], None]
        return (f.coordinates(x) @ f.basis) - mu

    z1 = mask(c.take(a["z"][:, 1:]), a["idx"])
    s = np.sqrt((np.mean(z0**2, axis=0) + np.mean(z1**2, axis=(0, 1))) / 2).clip(1e-6)
    np.savez(
        out / "scales.npz",
        scale=s,
        mu=mu,
        variance0=np.diag(f.c0) / s**2,
        variance1=np.diag(f.c1) / s**2,
    )
    # Real validation draws are only used to choose a checkpoint.
    rng = np.random.default_rng(10119)
    draws = []
    data = load("validation")
    for t, ids in groups("validation").items():
        draws.append(
            [c.encode(data[rng.choice(ids, 128, replace=True)]) for _ in range(8)]
        )
    v1 = mask(np.stack(draws), v["idx"]) / s
    vmean = mask(c.take(v["z"]), v["idx"])[:, 0] / s
    it = np.stack([a for a, b in partitions(len(a["names"]), "profile")])
    co = conditions(p, a["idx"])
    bank.update(
        var0=tensor(np.diag(f.c0) / s**2),
        var1=tensor(np.diag(f.c1) / s**2),
        x0=tensor(z0 / s),
        x1=tensor(z1[it] / s),
        train_cond=co[torch.arange(6)[:, None], it],
        val_cond=conditions(p, v["idx"]).repeat_interleave(8, dim=1),
        val_x=tensor(z0[rng.integers(len(z0), size=len(v["idx"]) * 8)] / s),
        val_y=tensor(v1),
        val_mu=tensor(vmean),
    )
    print("ready", bank["x1"].shape, bank["train_cond"].shape)


@torch.no_grad()
def validation(model, mode):
    y = bank["val_y"]
    pred = model.integrate(bank["val_x"], bank["val_cond"], mode).reshape_as(y)
    mse = (pred.mean(1) - bank["val_mu"]).square().mean()
    energy = (
        2 * torch.cdist(pred, y).mean()
        - torch.cdist(pred, pred).mean()
        - torch.cdist(y, y).mean()
    ) / math.sqrt(y.shape[-1])
    return float(mse + energy), float(mse), float(energy)


def job(arg, destination=None):
    seed, mode = arg
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = Velocity(bank["var0"], bank["var1"])
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.03)
    rng = torch.Generator().manual_seed(10100 + seed)

    def rand(shape):
        return torch.rand(shape, generator=rng)

    def integers(n, shape):
        return torch.randint(n, shape, generator=rng)

    best = math.inf
    hist = []
    start = time.perf_counter()
    for i in range(1, 1001):
        pop = integers(100, (6, 16)).repeat_interleave(4, dim=1)
        heads = torch.arange(6)[:, None]
        x0 = bank["x0"][integers(len(bank["x0"]), (6, 64))]
        x1 = bank["x1"][heads, pop, integers(8, (6, 64))]
        c = bank["train_cond"][heads, pop]
        ss = (6, 64, 1)
        t = rand(ss) * (rand(ss) > 0.1)
        zero = torch.zeros_like(t)
        h = 2.0 ** (-integers(4, ss).float() - 1)
        a = rand(ss) * (1 - 2 * h) * (rand(ss) > 0.1)
        u = model(torch.lerp(x0, x1, t), t, zero, c, mode == "reg")
        main = (u - (x1 if mode == "reg" else x1 - x0)).square().mean()
        loss = main
        if mode in ("sec", "cal") and i > 100:
            loss = loss + 0.25 * secant_loss(model, teacher, x0, x1, c, a, h)
        if mode == "cal" and i > 100:
            pred = x0 + model(x0, zero, torch.ones_like(zero), c)
            loss = loss + 0.5 * mmd(
                pred.reshape(6, 16, 4, -1), x1.reshape(6, 16, 4, -1)
            )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if mode in ("sec", "cal"):
            with torch.no_grad():
                for v, w in zip(teacher.parameters(), model.parameters(), strict=True):
                    v.lerp_(w, 0.01)
        if i % 100 == 0:
            score, err, energy = validation(model, mode)
            hist.append(
                (i, score, err, energy, float(main.detach()), float(loss.detach()))
            )
            if score < best and (original or i > 100):
                step = i
                best = score
                weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    info = dict(
        seed=seed,
        mode=mode,
        step=step,
        score=best,
        history=hist,
        seconds=time.perf_counter() - start,
        parameters=sum(x.numel() for x in model.parameters()),
    )
    if mode in ["sec", "cal"]:
        info["one"] = validation(model, "one")
        with torch.no_grad():
            a = model.integrate(bank["val_x"], bank["val_cond"], "one")
            b = model.integrate(bank["val_x"], bank["val_cond"], "cfm")
            info["one_rms"] = float((a - b).square().mean().sqrt())
    old = initial / f"{mode}_{seed}.json"
    if destination is None and not original and old.exists():
        past = json.loads(old.read_text())
        delta = np.max(abs(np.array(past["history"]) - np.array(hist)))
        info["max_history_difference"] = float(delta)
        assert delta < 1e-5, (mode, seed, delta)
    path = (out if destination is None else destination) / f"{mode}_{seed}"
    torch.save(weights, path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    return (seed, mode, step, best, info["seconds"])


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    prepare()
    with get_context("fork").Pool(10) as pool:
        for result in pool.imap_unordered(job, [(s, a) for s in seeds for a in arms]):
            print("done", result)
    print("finished")
