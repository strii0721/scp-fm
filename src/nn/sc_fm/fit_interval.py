"""Matched instantaneous, bootstrapped and calibrated population velocity fits."""

import copy
import math
import time
from dataclasses import dataclass

import torch

from src.nn.sc_fm.beta import secant_loss
from src.nn.sc_fm.population_loss import cosine, kernel_mmd

MODES = (
    "cfm",
    "cfm_tan",
    "sec",
    "sec_tan",
    "sec_mmd",
    "sec_lin",
    "sec_local",
    "sec_mid",
)


@dataclass(frozen=True)
class Schedule:
    steps: int = 1600
    groups: int = 12
    repeats: int = 4
    warm: int = 100
    weight: float = 0.25
    ramp: tuple = (200, 400)
    cal: float = 0.5
    local: float = 0.1
    ema: float = 0.99
    lr: float = 0.002
    decay: float = 0.01
    monitor: int = 25
    log: int = 200


def batch(data, g, b):
    def ids(n, size):
        return torch.randint(n, (size,), generator=g)

    rows = b.groups * b.repeats
    i = ids(len(data["c"]), b.groups).repeat_interleave(b.repeats)
    c = data["c"][i]
    x = data["source"][ids(len(data["source"]), rows)]
    y = data["target"][i, ids(data["target"].shape[1], rows)] - data["move"][i]

    def unit():
        return torch.rand(rows, 1, generator=g)

    time = unit() * (unit() > 0.1)
    h = 2.0 ** (-1 - ids(4, rows).float()[:, None])
    start = unit() * (1 - 2 * h) * (unit() > 0.1)
    return i, c, x, y, time, h, start


def calibration(mode, net, data, b, i, c, x, y):
    spans = time.perf_counter()
    n, r = b.groups, b.repeats
    method = (
        "tangent" if mode.endswith("tan") else "mid" if mode == "sec_mid" else "one"
    )
    pred = net.integrate(x, c, method, 4)
    t = time.perf_counter() - spans
    bw = None if mode == "sec_lin" else data["sigma"]
    lc = kernel_mmd(pred.view(n, r, -1), y.view(n, r, -1), bw).mean()
    lp = x.new_zeros(())
    if mode == "sec_local":

        def covariance(z):
            a = (z + data["move"][i]) / math.sqrt(x.shape[1])
            v = data["local"](a)
            return v.view(n, r, 13, 13).mean(1)

        lp = (covariance(pred) - covariance(y)).square().sum((-1, -2)).mean() / data[
            "norm"
        ]
    return lc, lp, t


def fit(net, data, mode, seed, cfg=Schedule()):
    """The validation split is absent from the fitting API."""
    if mode not in MODES or cfg.repeats < 2 or cfg.steps < 1:
        raise ValueError(
            "Expected a known objective and at least two independent samples"
        )
    teacher = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, cfg.steps, eta_min=cfg.lr * 0.1
    )
    g = torch.Generator().manual_seed(seed)
    times = dict.fromkeys(
        "sample instant secant endpoint measure grads backward ema".split(), 0.0
    )
    calls = dict.fromkeys(["instant", "teacher", "secant", "predict"], 0)
    trace = []
    grad = []
    sec = mode.startswith("sec")
    track = mode not in ("cfm", "sec")
    a0, a1 = cfg.ramp
    tic = time.perf_counter()
    stats = []
    for step in range(1, cfg.steps + 1):
        tick = time.perf_counter()
        i, c, x, y, t, h, a = batch(data, g, cfg)
        u = time.perf_counter()
        times["sample"] += u - tick
        v = net(torch.lerp(x, y, t), t, torch.zeros_like(t), c)
        base = (v - (y - x)).square().mean()
        calls["instant"] += 1
        loss = base
        tick = time.perf_counter()
        times["instant"] += tick - u
        ls, lc, lp = x.new_zeros(3)
        if sec and step > cfg.warm:
            ls = secant_loss(net, teacher, x, y, c, a, h)
            loss = loss + cfg.weight * ls
            calls["teacher"] += 2
            calls["secant"] += 1
        u = time.perf_counter()
        times["secant"] += u - tick
        if track and step > a0:
            lc, lp, dt = calibration(mode, net, data, cfg, i, c, x, y)
            cal = lc + cfg.local * lp
            loss = loss + cfg.cal * min(1.0, (step - a0) / (a1 - a0)) * cal
            calls["predict"] += 8 if mode == "sec_mid" else 1
            times["endpoint"] += dt
            tick = time.perf_counter()
            times["measure"] += tick - u - dt
            if step % cfg.monitor == 0:
                grad.append([step, *cosine(base, cal, net.parameters())])
            u = time.perf_counter()
            times["grads"] += u - tick
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        tick = time.perf_counter()
        times["backward"] += tick - u
        if sec:
            with torch.no_grad():
                for avg, param in zip(
                    teacher.parameters(), net.parameters(), strict=True
                ):
                    avg.lerp_(param, 1 - cfg.ema)
        times["ema"] += time.perf_counter() - tick
        stats.append(torch.stack([base, ls, lc, lp, loss]).detach())
        if step % cfg.log == 0 or step == cfg.steps:
            trace.append([step, *torch.stack(stats).mean(0).tolist()])
            stats.clear()
    net.eval()
    return dict(
        times=times,
        calls=calls,
        seconds=time.perf_counter() - tic,
        grad=grad,
        trace=trace,
        schedule=vars(cfg),
        mode=mode,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
    )
