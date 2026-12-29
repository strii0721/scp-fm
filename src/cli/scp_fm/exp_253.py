"""Fit ordered population charts, audit their differentiable inverse, and freeze."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.scp_fm.exp_233 import locations, partition, verify
from src.cli.scp_fm.exp_248 import load as reference
from src.cli.scp_fm.exp_248 import out as ordered
from src.cli.scp_fm.exp_251 import (
    bank,
    screens,
    train_seeds,
)
from src.cli.scp_fm.exp_251 import load as original
from src.cli.scp_fm.exp_251 import out as previous
from src.nn.sc_fm.structured import LocalCovariance
from src.nn.scp_fm.bootstrap_bank import coordinates
from src.nn.scp_fm.ordered import OrderedFlow

out = previous.parent / "exp_253"
keys = ("m2816", "m1280", "m4320")


def folder(seed, panel, key):
    return out / str(seed) / panel / key


def load(key, seed, panel):
    return OrderedFlow.load(folder(seed, panel, key) / "model")


def check(m, xx):
    mod = LocalCovariance(m)
    j = m.chart.main + 32
    x = xx.astype("f")
    truth = m.chart.restore(x / m.field.scale + m.field.center, expand=True)[
        ..., j : j + 224
    ].reshape(-1, 16, 14)
    h = torch.tensor(x, requires_grad=True)
    r = mod.rows(h)
    np.testing.assert_allclose(r.detach().numpy(), truth, atol=4e-5)
    v = mod(h)
    np.testing.assert_allclose(
        v.detach().numpy(), np.stack([np.cov(t[:, 1:].T) for t in truth]), atol=4e-6
    )
    v.square().sum().backward()
    n = h.grad.norm(dim=-1)
    assert torch.isfinite(h.grad).all() and n.min() > 0
    assert h.grad[:, -128:].count_nonzero() == 0
    return dict(
        error=float(abs(r.detach().numpy() - truth).max()), gradient=float(n.mean())
    )


def run(task):
    torch.set_num_threads(1)
    seed, panel = task
    tic = time.perf_counter()
    loc = locations(seed, panel)
    if all((folder(seed, panel, k) / "report.json").exists() for k in keys):
        return
    data = dict(np.load(loc["fit"] / "training.npz"))
    profiles = dict(np.load(loc["profiles"] / "table_composition.npz"))
    bg, _, idx, _, genes = partition(panel, "train", False)
    x = bg[np.random.default_rng([seed, 3, 1]).integers(len(bg), size=128)]
    for k in keys:
        d = folder(seed, panel, k)
        record = d / "report.json"
        if record.exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        old = original(k, seed, panel)
        m = OrderedFlow.rebuild(old, data, profiles, "arcsine")
        anchor = (
            reference("arcsine", ordered / panel)
            if seed == 13700 and k == "m2816"
            else None
        )
        info, pred = verify(m, x, idx, genes, anchor)
        m.save(d / "model")
        q = load(k, seed, panel)
        np.testing.assert_array_equal(q.predict(x, genes[idx[0]], 43)[0], pred)
        u = old.encode(x)
        np.testing.assert_array_equal(q.encode(x), u)
        np.testing.assert_array_equal(
            q.coordinates(u)[:-128], old.coordinates(u)[:-128]
        )
        np.testing.assert_array_equal(
            q.targets(q.coordinates(u))[0], old.targets(old.coordinates(u))[0]
        )
        for role in ("train", "validation"):
            with np.load(bank(seed, panel, role)) as a:
                names = a["names"]
                if role == "train":
                    np.testing.assert_array_equal(a["idx"], idx)
                else:
                    assert not set(a["idx"]) & set(idx)
                y, z = [coordinates(q, a[t]) for t in ("source", "target")]
            v = np.vstack([a.reshape(-1, q.width)[:8] for a in [y, z]])
            info[role] = check(q, v)
            np.savez(d / (role + ".npz"), source=y, target=z, names=names)
        info.update(width=q.width, elapsed=time.perf_counter() - tic)
        record.write_text(json.dumps(info, indent=2))
        print(seed, panel, k, info["train"], round(info["elapsed"], 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    tasks = [(s, p) for s in train_seeds for p in (sys.argv[1:] or screens)]
    with get_context("fork").Pool(
        int(os.getenv("WORKERS", 3)), maxtasksperchild=1
    ) as pool:
        pool.map(run, tasks, chunksize=1)
    print("ordered states ready")
