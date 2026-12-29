"""Cross-fitted neural CFM around the exact population prior on three panels."""

import copy
import json
import math
import os
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_147 import out as draws
from src.cli.scp_fm.exp_147 import previous
from src.nn.sc_fm.beta import secant_loss
from src.nn.sc_fm.joint import tensor, training_prediction
from src.nn.sc_fm.population_loss import cosine, energy, kernel_mmd
from src.nn.sc_fm.structured import LocalCovariance, Structured
from src.nn.scp_fm.psi import AllocatedFlow

cfg = json.loads(Path("configs/experiments/exp_148.yaml").read_text())
out = draws.parent / "exp_148"
state = {}


def prepare(panel, destination=out, recenter=None):
    p = destination / panel
    p.mkdir(parents=True, exist_ok=True)
    m = AllocatedFlow.load(previous / panel / "psi")
    f = m.field
    a = np.load(draws / panel / "train.npz")
    b = np.load(draws / panel / "validation.npz")
    np.testing.assert_array_equal(f.codec.model.train["idx"], a["idx"])
    assert not set(a["names"]) & set(b["names"])
    h = training_prediction(f)
    _, d = m.prepare(a["names"])
    hc, dc = m.prepare(b["names"])
    u = h @ f.basis
    scale = np.sqrt(np.mean(u**2, axis=0)).clip(1e-6)
    units = math.sqrt(m.width)
    z0 = tensor(a["controls"] * units)
    move = tensor((h + d + f.mean) * units)
    z1 = tensor(a["targets"] * units) - move[:, None]
    if recenter is not None:
        delta = recenter(m, z1, move, p)
        move = move + delta
        z1 = z1 - delta[:, None]
    src = tensor(b["controls"] * units)
    ref = tensor((b["targets"] - (hc + dc + f.mean)[:, None]) * units)
    local = LocalCovariance(m)
    check = local.rows(z0[:12] / units).numpy()
    truth = m.from_coordinates(z0[:12].numpy() / units)[:, -224:].reshape(-1, 16, 14)
    np.testing.assert_allclose(check, truth, atol=4e-5)
    demo = Structured.of(m)
    bandwidth = (z1[:, 0::2] - z1[:, 1::2]).square().mean(-1).sqrt().median() * tensor(
        [0.5, 1.0, 2.0]
    )
    local_norm = (
        torch.cat([local(t / units) for t in z0.split(64)])
        .square()
        .sum((-1, -2))
        .mean()
    )
    state.clear()
    state.update(
        z0=z0,
        z1=z1,
        src=src,
        ref=ref,
        c=tensor(u / scale),
        co=tensor((hc @ f.basis) / scale),
        move=move,
        model=demo,
        dest=p,
        scale=scale,
        units=units,
        local=local,
        local_norm=local_norm,
        sigma=bandwidth,
    )
    base = validate(demo)
    (p / "design.json").write_text(
        json.dumps(
            dict(
                panel=panel,
                width=m.width,
                local_error=float(np.abs(check - truth).max()),
                parameters=sum(a.numel() for a in demo.parameters()),
                bandwidth=bandwidth.tolist(),
                denominator=float(local_norm),
                initial=base,
            ),
            indent=2,
        )
    )
    print("prepared", panel, z0.shape, z1.shape, src.shape, base)


@torch.no_grad()
def validate(m, steps=8, save=None):
    x, r = state["src"], state["ref"]
    c = state["co"].repeat_interleave(x.shape[1], dim=0)
    y = m.integrate(x.flatten(0, 1), c, "mid", steps).view_as(x)
    e = energy(y, r)
    v = y.var(1).mean(1)
    w = r.var(1).mean(1)
    diff = (y.mean(1) - r.mean(1)).square().mean(-1)
    mmd = kernel_mmd(y, r, state["sigma"])
    if save is not None:
        np.savez(
            save,
            energy=e.numpy(),
            mean=diff.numpy(),
            pred=v.numpy(),
            truth=w.numpy(),
            mmd=mmd.numpy(),
        )
    return [
        float(e.mean()),
        float(mmd.mean()),
        float(diff.mean()),
        float(v.mean() / w.mean()),
    ]


@torch.no_grad()
def discrepancy(m):
    x = state["src"][:, 0].contiguous()
    c = state["co"]
    y = m.integrate(x, c, "mid", 128)

    def err(mode, n):
        return (m.integrate(x, c, mode, n) - y).square().mean(-1).sqrt().numpy()

    return {
        k: err(mode, n)
        for k, mode, n in [
            ("tangent", "tangent", 1),
            ("secant", "one", 1),
            ("sec4", "secant", 4),
            ("mid16", "mid", 16),
            ("mid64", "mid", 64),
        ]
    }


def train(args):
    mode, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    p = state["dest"] / f"{mode}_{seed}"
    p.mkdir(exist_ok=True)
    m = copy.deepcopy(state["model"])
    # Randomize the feature network; the zero last layer keeps identical initial flows.
    for layer in m.mlp[:-1]:
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()
    teacher = copy.deepcopy(m).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    n, r = cfg["groups"], cfg["repeats"]
    ss = (n * r, 1)
    g = torch.Generator().manual_seed(seed + 14801)
    record, grad = [], []
    times = {
        k: 0.0
        for k in [
            "sample",
            "instant",
            "secant",
            "endpoint",
            "measure",
            "grad_check",
            "backward",
            "teacher",
            "validation",
        ]
    }
    calls = {k: 0 for k in ["instant", "teacher", "student", "endpoint"]}
    sec = mode.startswith("sec")
    calibrate = mode not in ["cfm", "sec"]
    a0, a1 = cfg["ramp"]

    def ints(k, shape):
        return torch.randint(k, shape, generator=g)

    def rand():
        return torch.rand(ss, generator=g)

    tic = time.perf_counter()
    timer = [tic]

    def span(key):
        now = time.perf_counter()
        times[key] += now - timer[0]
        timer[0] = now

    stats = []
    for step in range(1, cfg["steps"] + 1):
        i = ints(len(state["c"]), (n,)).repeat_interleave(r)
        x = state["z0"][ints(len(state["z0"]), (n * r,))]
        y = state["z1"][i, ints(state["z1"].shape[1], (n * r,))]
        c = state["c"][i]
        t = rand() * (rand() > 0.10)
        z = torch.zeros_like(t)
        h = 2.0 ** (-1 - ints(4, ss).float())
        a = rand() * (1 - 2 * h) * (rand() > 0.10)
        span("sample")
        loss = (m(torch.lerp(x, y, t), t, z, c) - (y - x)).square().mean()
        instant = loss
        calls["instant"] += 1
        span("instant")
        ls, lc, lp = z.new_zeros(3)
        if sec and step > cfg["warm"]:
            ls = secant_loss(m, teacher, x, y, c, a, h)
            loss = loss + cfg["secant"] * ls
            calls["teacher"] += 2
            calls["student"] += 1
        span("secant")
        if calibrate and step > a0:
            method = (
                "tangent"
                if mode.endswith("tan")
                else ("mid" if mode == "sec_mid" else "one")
            )
            pred = m.integrate(x, c, method, 4)
            calls["endpoint"] += 8 if method == "mid" else 1
            span("endpoint")
            bw = None if mode.endswith("lin") else state["sigma"]
            lc = kernel_mmd(pred.view(n, r, -1), y.view(n, r, -1), bw).mean()
            if mode == "sec_local":

                def features(v):
                    cov = state["local"]((v + state["move"][i]) / state["units"])
                    return cov.view(n, r, 13, 13).mean(1)

                lp = (features(pred) - features(y)).square().sum(
                    (-1, -2)
                ).mean() / state["local_norm"]
            cal = lc + cfg["local"] * lp
            loss = loss + cfg["cal"] * min(1.0, (step - a0) / (a1 - a0)) * cal
            span("measure")
            if step % cfg["monitor"] == 0:
                grad.append([step, *cosine(instant, cal, m.parameters())])
                span("grad_check")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        span("backward")
        if sec:
            with torch.no_grad():
                for u, v in zip(teacher.parameters(), m.parameters(), strict=True):
                    u.lerp_(v, 1 - cfg["ema"])
        span("teacher")
        stats.append([float(q.detach()) for q in [instant, ls, lc, lp, loss]])
        if step % cfg["step"] == 0:
            record.append([step, *validate(m), *np.mean(stats, axis=0).tolist()])
            stats.clear()
            if step >= cfg["first"]:
                torch.save(m.mlp.state_dict(), p / f"head_{step}.pt")
            span("validation")
    report = dict(
        mode=mode,
        seed=seed,
        history=record,
        grad=grad,
        seconds=time.perf_counter() - tic,
        cost=times,
        calls=calls,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (p / "train.json").write_text(json.dumps(report, indent=2))
    return (mode, seed, round(report["seconds"], 2), record[-1][1:5])


def select(mode):
    pp = [state["dest"] / f"{mode}_{s}" for s in cfg["seeds"]]
    scores = np.asarray(
        [json.loads((p / "train.json").read_text())["history"] for p in pp]
    )
    eligible = np.flatnonzero(scores[0, :, 0] >= cfg["first"])
    j = eligible[np.argmin(scores[:, eligible, 1].mean(0))]
    step = int(scores[0, j, 0])
    return [(p, step) for p in pp]


def save_selected(job):
    p, step = job
    net = copy.deepcopy(state["model"])
    net.mlp.load_state_dict(
        torch.load(p / f"head_{step}.pt", map_location="cpu", weights_only=True)
    )
    net.save(p / "model.pt", state["scale"])
    m, scale = Structured.load(p / "model.pt")
    np.testing.assert_allclose(scale, state["scale"])
    scores = validate(m, 16, p / "validation.npz")
    err = discrepancy(m)
    np.savez(p / "discrepancy.npz", **err)
    (p / "selection.json").write_text(
        json.dumps(
            dict(
                step=step,
                validation=scores,
                approximation={k: float(v.mean()) for k, v in err.items()},
            ),
            indent=2,
        )
    )
    return p.name, step, scores[0], float(err["secant"].mean())


def run(panel, destination=out, recenter=None):
    prepare(panel, destination, recenter)
    work = [(k, s) for s in cfg["seeds"] for k in cfg["modes"]]
    n = int(os.getenv("WORKERS", "8"))
    with get_context("fork").Pool(n) as pool:
        for row in pool.imap_unordered(train, work):
            print("fit", panel, row)
        jobs = sum([select(k) for k in cfg["modes"]], [])
        for row in pool.imap_unordered(save_selected, jobs):
            print("selected", panel, row)
    print("finished", panel)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel)
