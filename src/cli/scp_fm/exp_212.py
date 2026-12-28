"""Train conditional population dynamics without access to validation responses."""

import copy
import json
import math
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.scp_fm.exp_211 import load, panels
from src.cli.scp_fm.exp_211 import out as bank
from src.nn.sc_fm.block_velocity import BlockVelocity, instant, load_velocity
from src.nn.sc_fm.joint import tensor, training_prediction
from src.nn.sc_fm.population_loss import energy
from src.nn.sc_fm.structured import Structured
from src.nn.scp_fm.bootstrap_bank import coordinates

out = bank.parent / "exp_212"
keys = ["m1280", "m2816", "m4320", "m5376", "top16", "p164"]
modes = ["estimated", "centered", "residual"]
all_modes = ["translation", "affine", *modes]
state = {}
seed = 21200


def contexts(m, names, scale=None):
    f = m.field
    h, d = m.prepare(names)
    if scale is None:
        h = training_prediction(f)
        scale = np.sqrt(np.mean((h @ f.basis) ** 2, axis=0)).clip(1e-6)
    return (
        tensor(h @ f.basis / scale),
        tensor((h + d + f.mean) * math.sqrt(m.width)),
        scale,
    )


def endpoint(m, panel, role):
    with np.load(bank / panel / (role + ".npz")) as a:
        x = tensor(coordinates(m, a["source"]) * math.sqrt(m.width))
        y = tensor(coordinates(m, a["target"]) * math.sqrt(m.width))
        return x, y, a["names"]


def prepare(m, panel, dest):
    x, y, names = endpoint(m, panel, "train")
    c, move, scale = contexts(m, names)
    assert len(x) == 4096 and y.shape[1] == 64 and c.shape[0] == len(y)
    x0 = x[:3584]
    train = y[:, :56]
    center = train.mean(1)
    hold = x[3584:]
    I = torch.randint(
        len(hold), (len(y), 8), generator=torch.Generator().manual_seed(seed + 1)
    )
    state.clear()
    state.update(
        x=x0,
        y=train,
        c=c,
        estimated=move,
        centered=center,
        scale=scale,
        hold=hold[I],
        ref=y[:, 56:],
        dest=dest,
        m=m,
        names=names,
    )
    np.savez(
        dest / "training.npz",
        names=names,
        scale=scale,
        estimated=move.numpy(),
        center=center.numpy(),
        hold_index=I.numpy(),
        width=m.width,
        sections=[len(l) for l in m.chart.sections],
    )


@torch.no_grad()
def error(net, x, y, c, move, repeat=4):
    # Common stratified times, identical across all architectures.
    a = x.flatten(0, 1)
    b = y.flatten(0, 1) - move.repeat_interleave(y.shape[1], dim=0)
    cond = c.repeat_interleave(y.shape[1], dim=0)
    g = torch.Generator().manual_seed(seed + 2)
    scores = []
    for j in range(repeat):
        t = (torch.rand(len(a), 1, generator=g) + j) / repeat
        vals = []
        for start in range(0, len(a), 256):
            i = slice(start, start + 256)
            delta = b[i] - a[i]
            est = 0 if net is None else instant(net, a[i] + t[i] * delta, t[i], cond[i])
            vals.append((delta - est).square().mean(1))
        scores.append(torch.cat(vals).view(x.shape[:2]).mean(1))
    return torch.stack(scores).mean(0)


def fit(mode):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    path = state["dest"] / mode
    path.mkdir(exist_ok=True)
    m = state["m"]
    x, y, c = state["x"], state["y"], state["c"]
    move = state["estimated" if mode == "estimated" else "centered"]
    net = Structured.of(m) if mode == "residual" else BlockVelocity.of(m)
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=1600, eta_min=2e-4
    )
    gen = torch.Generator().manual_seed(seed + 3)
    history = []
    best = math.inf
    t0 = time.perf_counter()
    values = []
    for update in range(1, 1601):
        n = 96
        i = torch.randint(len(y), (n,), generator=gen)
        j = torch.randint(y.shape[1], (n,), generator=gen)
        a = x[torch.randint(len(x), (n,), generator=gen)]
        delta = y[i, j] - move[i] - a
        t = torch.rand(n, 1, generator=gen)
        v = instant(net, a + t * delta, t, c[i])
        loss = (v - delta).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        scheduler.step()
        values.append(float(loss.detach()))
        if update % 400 == 0:
            score = float(error(net, state["hold"], state["ref"], c, move).mean())
            history.append([update, float(np.mean(values)), score])
            if score < best:
                step, best = update, score
                selected = copy.deepcopy(net).eval()
            values.clear()
    elapsed = time.perf_counter() - t0
    selected.save(path / "model.pt", state["scale"])
    check, s = load_velocity(mode, path / "model.pt")
    np.testing.assert_allclose(s, state["scale"], rtol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(
            selected.integrate(x[:8], c[:8], steps=4),
            check.integrate(x[:8], c[:8], steps=4),
        )
    info = dict(
        history=history,
        selected=step,
        seconds=elapsed,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        fixed=sum(b.numel() for b in net.buffers()),
    )
    (path / "train.json").write_text(json.dumps(info, indent=2))
    return mode, step, round(best, 5), round(elapsed, 2)


def train(panel, k):
    path = out / panel / k
    path.mkdir(exist_ok=True, parents=True)
    if all((path / m / "train.json").is_file() for m in modes):
        return
    m = load(k, panel)
    prepare(m, panel, path)
    print("prepared", panel, k, m.width, flush=True)
    with get_context("fork").Pool(
        min(len(modes), int(os.getenv("WORKERS", "3")))
    ) as pool:
        for result in pool.imap_unordered(fit, modes):
            print("fit", panel, k, result, flush=True)
    state.clear()


@torch.no_grad()
def evaluate(panel, k):
    dest = out / panel / k
    m = load(k, panel)
    with np.load(dest / "training.npz") as a:
        scale = a["scale"]
        train_names = a["names"]
    assert all((dest / v / "train.json").is_file() for v in modes)
    x, y, names = endpoint(m, panel, "validation")
    assert not set(names) & set(train_names)
    c, move, _ = contexts(m, names, scale)
    cond = c.repeat_interleave(x.shape[1], dim=0)
    sections = list(m.chart.sections) + [np.arange(m.width)]
    assert np.array_equal(np.concatenate(sections[:-1]), sections[-1])
    scores, blocks = [], []
    z = x.flatten(0, 1)
    for mode in all_modes:
        net = None
        if mode == "affine":
            net = Structured.of(m).eval()
        elif mode != "translation":
            net, v = load_velocity(mode, dest / mode / "model.pt")
            np.testing.assert_allclose(scale, v, rtol=1e-6)
        velocity = error(net, x, y, c, move, 8)
        start = time.perf_counter()
        u = z if net is None else net.integrate(z, cond, steps=16)
        seconds = (time.perf_counter() - start) / len(z)
        s = z[:64] if net is None else net.integrate(z[:64], cond[:64], steps=64)
        deviation = float((u[:64] - s).norm() / s.norm())
        pred = u.view_as(y) + move[:, None]

        def compare(ix):
            a, b = pred[:, :, ix], y[:, :, ix]
            v = a.var(1).mean(1)
            w = b.var(1).mean(1)
            mse = (a.mean(1) - b.mean(1)).square().mean(1)
            return torch.stack(
                [energy(a, b), v, w, mse, mse - (v + w) / a.shape[1]], dim=1
            )

        q = torch.stack([compare(i) for i in sections], dim=1)
        blocks.append(q.numpy())
        r = torch.column_stack(
            [
                velocity,
                q[:, -1],
                torch.full_like(velocity, seconds),
                torch.full_like(velocity, deviation),
            ]
        )
        if not torch.isfinite(r).all():
            raise ArithmeticError("Divergence")
        scores.append(r.numpy())
        print(panel, k, mode, r.mean(0).numpy().round(6).tolist(), flush=True)
    np.savez(
        dest / "metrics.npz",
        names=names,
        modes=all_modes,
        blocks=np.stack(blocks, 1),
        values=np.stack(scores, 1),
        metrics=[
            "velocity",
            "energy",
            "variance",
            "reference",
            "mse",
            "bias",
            "seconds",
            "discretization",
        ],
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    todo = [(panel, k) for panel in sys.argv[1:] or ["H1", *panels] for k in keys]
    for panel, k in todo:
        train(panel, k)
    for panel, k in todo:
        evaluate(panel, k)


if __name__ == "__main__":
    main()
