"""Vary only the residual condition centers during otherwise identical CFM."""

import json
import math
import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.scp_fm.exp_237 import Paired, identify, lock
from src.cli.scp_fm.exp_254 import (
    contexts,
    fetch,
    folder,
    key,
    prepare,
    screens,
    train_seeds,
)
from src.cli.scp_fm.exp_254 import out as fits
from src.nn.sc_fm.block_velocity import IntervalBlocks
from src.nn.sc_fm.fit_interval import fit
from src.nn.sc_fm.joint import tensor
from src.nn.sc_fm.population_loss import energy

out = fits.parent / "exp_259"
arms = [
    "centered",
    "quarter",
    "half",
    "three_quarters",
    "cfm",
    "reverse",
    "shuffled",
    "no_center_condition",
    "no_condition",
]
parts = "position axes depth graph local profile residual_space complement full".split()
metrics = "pred_var real_var gap pred_drift real_drift".split()


def shifts(move, mu):
    r = mu - move
    i = torch.randperm(len(r), generator=torch.Generator().manual_seed(25901))
    j = torch.empty_like(i)
    j[i] = i.roll(1)
    assert not torch.any(j == torch.arange(len(j)))
    return dict(
        centered=mu,
        quarter=mu - r * 0.25,
        half=mu - r * 0.5,
        three_quarters=mu - r * 0.75,
        cfm=move,
        reverse=mu + r,
        shuffled=mu - r[j],
        no_center_condition=mu,
        no_condition=move,
    )


def split(a, lengths, q):
    projection = a @ q
    return [*a.split(lengths, dim=-1), projection, a - projection @ q.T, a]


def train_moments(y, move, lengths, q):
    values = []
    for x in split(y - move[:, None], lengths, q):
        m = x.mean(1, keepdim=True)

        def power(v):
            return v.square().sum(-1).mean(1) / y.shape[-1]

        a, b, c = power(x - m), power(m), power(x)
        torch.testing.assert_close(a + b, c, rtol=2e-5, atol=1e-6)
        values.append(torch.stack([a, b, c], 1))
    return torch.stack(values, 1)


def measure(a, b, width):
    n = a.shape[1]
    va = a.var(1).sum(1) / width
    vb = b.var(1).sum(1) / width
    u, v = a.mean(1), b.mean(1)
    return torch.stack(
        [
            va,
            vb,
            (u - v).square().sum(1) / width - (va + vb) / n,
            u.square().sum(1) / width - va / n,
            v.square().sum(1) / width - vb / n,
        ],
        1,
    )


@torch.no_grad()
def score(net, source, truth, conditions, offset, lengths, q):
    x = source.flatten(0, 1)
    c = conditions.repeat_interleave(source.shape[1], 0)
    z = net.integrate(x, c, steps=32).view_as(source)
    target = truth - offset[:, None]
    e = energy(z, target)
    a = split(z, lengths, q)
    b = split(target, lengths, q)
    values = torch.stack(
        [measure(u, v, x.shape[-1]) for u, v in zip(a, b, strict=True)], 1
    )
    torch.testing.assert_close(
        values[:, -1], values[:, -3:-1].sum(1), atol=1e-5, rtol=5e-5
    )
    torch.testing.assert_close(
        values[:, -1], values[:, :6].sum(1), atol=1e-5, rtol=5e-5
    )
    assert torch.isfinite(values).all()
    return e.numpy(), values.numpy()


def run(task):
    seed, panel = task
    dest = out / str(seed) / panel
    dest.mkdir(parents=True, exist_ok=True)
    summary = dest / "summary.npz"
    if summary.exists():
        return
    torch.set_num_threads(1)
    m, data, hold, info, scale, mu = prepare(seed, panel, key)
    move = data["move"]
    delta = mu - move
    u, s, v = torch.linalg.svd(delta.double(), full_matrices=False)
    keep = s > s[0] * 1.0e-6
    q = v[keep].T.float().contiguous()
    widths = [len(j) for j in m.chart.sections]
    train = train_moments(data["target"], move, widths, q)
    init = seed + 25400
    mapping = shifts(move, mu)
    assert list(mapping) == arms
    assert len(widths) == 6
    results = []
    for k, d in mapping.items():
        file = dest / (k + ".json")
        if file.exists():
            continue
        torch.manual_seed(init)
        net = IntervalBlocks.of(m)
        dataset = dict(data, move=d)
        if k.startswith("no_"):
            dataset["c"] = torch.zeros_like(data["c"])
        info = fit(net, dataset, "cfm", init + 1)
        if k in ("cfm", "centered"):
            a = fits / str(seed) / panel
            model, _ = fetch(a, "cfm" if k == "cfm" else "centered_cfm")
            for x, y in zip(net.parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(x, y, atol=0, rtol=0)
        net.save(dest / (k + ".pt"), scale)
        file.write_text(json.dumps(info))
        print(seed, panel, k, round(info["seconds"], 2), flush=True)
    # Load held-out responses only after fitting every arm.
    with np.load(folder(seed, panel, key) / "validation.npz") as f:
        names = f["names"]
        source = tensor(f["source"] * math.sqrt(m.width))
        truth = tensor(f["target"] * math.sqrt(m.width))
    context, offset, _ = contexts(m, names, scale)
    assert not set(names) & set(m.genes[m.field.codec.model.train["idx"]])
    for k in arms:
        model, _ = IntervalBlocks.load(dest / (k + ".pt"))
        c = torch.zeros_like(context) if k.startswith("no_") else context
        results.append(score(model, source, truth, c, offset, widths, q))
    values = np.stack([v for _, v in results], 1)
    e = np.stack([v for v, _ in results], 1)
    np.savez(
        summary,
        names=names,
        arms=arms,
        energy=e,
        values=values,
        train=train.numpy(),
        singular=s.numpy(),
        rank=len(q.T),
        parts=parts,
        metrics=metrics,
    )
    print("variance", seed, panel, values.mean(0)[:, -1, 0].round(3), flush=True)


def combine(out=out, arms=arms):
    ids = []
    bg = []
    values = []
    scores = []
    for panel in screens:
        rows = [np.load(out / str(s) / panel / "summary.npz") for s in train_seeds]
        for r in rows:
            np.testing.assert_array_equal(r["arms"], arms)
            np.testing.assert_array_equal(r["names"], rows[0]["names"])
        ids.extend(identify(lock, rows[0]["names"], "validation"))
        bg.extend(["H1" if panel == "H1" else "KOLF"] * len(rows[0]["names"]))
        values.append(np.stack([r["values"] for r in rows], 1))
        scores.append(np.stack([r["energy"] for r in rows], 1))
    a = np.concatenate(values)
    v = np.concatenate(scores)
    b = Paired(bg, ids)
    s = a.mean(1)
    diff = s[:, 4] - s[:, 0]
    np.savez(
        out / "combined.npz",
        values=a,
        energy=v,
        targets=ids,
        background=bg,
        arms=arms,
        metrics=metrics,
        parts=parts,
        summary=b.summarize(s),
        scores=b.summarize(v.mean(1)),
        diff=b.summarize(diff),
        energy_diff=b.summarize(v.mean(1)[:, 4] - v.mean(1)[:, 0]),
    )
    print("checked centers")


if __name__ == "__main__":
    torch.set_num_threads(1)
    tasks = [(s, p) for s in train_seeds for p in (sys.argv[1:] or screens)]
    with get_context("fork").Pool(
        int(os.environ.get("WORKERS", 4)), maxtasksperchild=1
    ) as pool:
        pool.map(run, tasks, chunksize=1)
    if all(
        (out / str(s) / p / "summary.npz").exists()
        for s in train_seeds
        for p in screens
    ):
        combine()
