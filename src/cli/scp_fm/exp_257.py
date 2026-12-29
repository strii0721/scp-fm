"""Disentangle numerical accuracy, velocity error and endpoint distributions."""

import json
import math
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.scp_fm.exp_212 import contexts, error
from src.cli.scp_fm.exp_237 import Paired, identify, lock
from src.cli.scp_fm.exp_254 import (
    fetch,
    folder,
    key,
    load,
    modes,
    screens,
    train_seeds,
)
from src.cli.scp_fm.exp_254 import out as fits
from src.nn.pop_fm.beta.compact.ordered import coordinates, inverse
from src.nn.sc_fm.joint import tensor
from src.nn.sc_fm.population_loss import energy, kernel_mmd
from src.nn.sc_fm.reference import deviation
from src.nn.sc_fm.structured import Structured

out = fits.parent / "exp_257"
arms = ["translation", "affine", *modes]
metrics = "velocity energy mmd pred_var true_var mean2 bias2 negative prob_error relative tangent_energy tangent_mmd one_energy one_mmd sec4_energy sec4_mmd".split()
numerics = "rk16_32 last_delta tangent one sec4 mid16 mid32 displacement".split()
contrasts = (
    [(k, "cfm") for k in arms if k != "cfm"]
    + [
        ("sec_mmd", k)
        for k in ("sec", "sec_tan", "sec_local", "sec_lin", "sec_mid", "cfm_tan")
    ]
    + [("centered_sec_mmd", "centered_cfm"), ("prior_sec_mmd", "prior_cfm")]
)


def projection(m, u):
    a = u.numpy()[..., -128:] / math.sqrt(m.width)
    s = m.field.scale[-128:]
    v = m.field.center[-128:]
    p = inverse(a / s + v, m.style, project=False).reshape(*a.shape[:-1], 4, 32)
    p = np.concatenate([p, 1 - p.sum(-1, keepdims=True)], -1)
    n = (-p).clip(0).sum((-2, -1))
    q = inverse(a / s + v, m.style)
    delta = np.linalg.norm((coordinates(q, m.style) - v) * s - a, axis=-1)
    return tensor(
        np.column_stack(
            [
                (n > 1e-7).mean(1),
                n.mean(1),
                (delta / np.linalg.norm(a, axis=-1).clip(1e-9)).mean(1),
            ]
        )
    )


def measure(x, y):
    a, b = x.var(1).mean(1), y.var(1).mean(1)
    d = (x.mean(1) - y.mean(1)).square().mean(-1)
    return torch.stack([energy(x, y), a, b, d, d - (a + b) / x.shape[1]], 1)


def field(m, path, name, scale):
    if name == "translation":
        return None
    if name == "affine":
        return Structured.of(m).eval()
    net, s = fetch(path, name)
    np.testing.assert_array_equal(s, scale)
    return net


@torch.no_grad()
def score(m, x, y, c, move, bw, net):
    tic = time.perf_counter()
    velocity = error(net, x, y, c, move)
    z = x.flatten(0, 1)
    h = c.repeat_interleave(x.shape[1], dim=0)
    if net is not None:
        e, steps = deviation(net, x[:, :2].flatten(0, 1), c.repeat_interleave(2, dim=0))
        e = e.view(len(c), 2, -1)
    else:
        e = x.new_zeros(len(c), 2, len(numerics))
        steps = 0
    start = time.perf_counter()
    u = z if net is None else net.integrate(z, h, "mid", 32)
    seconds = (time.perf_counter() - start) / len(z)
    pred = u.view_as(y) + move[:, None]
    ix = list(m.chart.sections) + [np.arange(m.width)]
    np.testing.assert_array_equal(np.concatenate(ix[:-1]), ix[-1])
    blocks = torch.stack([measure(pred[:, :, j], y[:, :, j]) for j in ix], 1)
    values = [
        velocity,
        blocks[:, -1, 0],
        kernel_mmd(pred, y, bw),
        blocks[:, -1, 1:],
        projection(m, pred),
    ]
    for method, k in [("tangent", 1), ("one", 1), ("secant", 4)]:
        q = z if net is None else net.integrate(z, h, method, k)
        a = q.view_as(y) + move[:, None]
        values.extend([energy(a, y), kernel_mmd(a, y, bw)])
    a = torch.column_stack(values)
    assert a.shape == (len(c), len(metrics)) and torch.isfinite(a).all()
    return dict(
        values=a.numpy(),
        steps=steps,
        ref=e.numpy(),
        blocks=blocks.numpy(),
        elapsed=time.perf_counter() - tic,
        per_cell_group=seconds,
    )


def run(task):
    torch.set_num_threads(1)
    seed, panel = task
    path = fits / str(seed) / panel
    d = out / str(seed) / panel
    d.mkdir(exist_ok=True, parents=True)
    if (d / "summary.npz").exists() or not (path / "cfm" / "fit.json").exists():
        return
    m = load(key, seed, panel)
    bw = tensor(json.loads((path / "design.json").read_text())["sigma"])
    _, scale = fetch(path, "cfm")
    with np.load(folder(seed, panel, key) / "validation.npz") as f:
        x = tensor(f["source"] * math.sqrt(m.width))
        y = tensor(f["target"] * math.sqrt(m.width))
        names = f["names"]
    assert x.shape == y.shape == (len(names), 12, m.width)
    assert not set(names) & set(m.genes[m.field.codec.model.train["idx"]])
    c, move, _ = contexts(m, names, scale)
    for name in arms:
        output = d / (name + ".npz")
        if output.exists() or (
            name in modes and not (path / name / "fit.json").exists()
        ):
            continue
        a = score(m, x, y, c, move, bw, field(m, path, name, scale))
        np.savez(output, **a, names=names)
        print(
            seed,
            panel,
            name,
            round(a["elapsed"], 2),
            a["values"][:, 1].mean().round(5),
            flush=True,
        )
    if all((d / (k + ".npz")).exists() for k in arms):
        rows = [dict(np.load(d / (k + ".npz"))) for k in arms]
        h = {
            k: np.stack([v[k] for v in rows], axis=1 if np.ndim(rows[0][k]) else 0)
            for k in rows[0]
            if k != "names"
        }
        np.savez(
            d / "summary.npz",
            **h,
            names=names,
            arms=arms,
            metrics=metrics,
            numerics=numerics,
        )


def combine():
    result = {}
    ids = []
    background = []
    for panel in screens:
        rows = [np.load(out / str(s) / panel / "summary.npz") for s in train_seeds]
        for row in rows:
            np.testing.assert_array_equal(row["names"], rows[0]["names"])
            np.testing.assert_array_equal(row["arms"], arms)
        ids.extend(identify(lock, rows[0]["names"], "validation"))
        background.extend(["H1" if panel == "H1" else "KOLF"] * len(rows[0]["names"]))
        for k in ("values", "ref", "blocks"):
            result.setdefault(k, []).append(np.stack([r[k] for r in rows], 1))
    pooled = {k: np.concatenate(a) for k, a in result.items()}
    paired = Paired(background, ids)
    v = pooled["values"].mean(1)
    e = pooled["ref"].mean((1, 3))
    np.savez(
        out / "combined.npz",
        **pooled,
        targets=ids,
        background=background,
        scores=paired.summarize(v),
        approximation=paired.summarize(e),
        diff=paired.compare(v, arms, contrasts),
        blocks_summary=paired.summarize(pooled["blocks"].mean(1)),
        sec_minus_tan=paired.summarize(e[:, :, 3] - e[:, :, 2]),
        metrics=metrics,
        arms=arms,
        tests=contrasts,
        numerics=numerics,
    )
    print("combined trajectories", len(paired.groups), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    tasks = [(s, p) for s in train_seeds for p in (sys.argv[1:] or screens)]
    with get_context("fork").Pool(
        int(os.getenv("WORKERS", 3)), maxtasksperchild=1
    ) as pool:
        pool.map(run, tasks, chunksize=1)
    if all(
        (out / str(s) / p / "summary.npz").exists()
        for s in train_seeds
        for p in screens
    ):
        combine()
    else:
        print("Scored all available models; rerun after EXP_254")
