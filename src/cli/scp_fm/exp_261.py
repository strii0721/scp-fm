"""Distinguish residual-direction variance from leakage through shared gates."""

import json
import math
import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.scp_fm.exp_259 import (
    combine,
    contexts,
    folder,
    key,
    metrics,
    parts,
    prepare,
    score,
    screens,
    train_seeds,
)
from src.cli.scp_fm.exp_259 import out as old
from src.nn.sc_fm.fit_interval import fit
from src.nn.sc_fm.joint import tensor
from src.nn.sc_fm.separated import Separated

out = old.parent / "exp_261"
arms = ["cfm", "response", "partial", "random", "full", "centered", "split_centered"]


def run(task):
    seed, panel = task
    d = out / str(seed) / panel
    d.mkdir(exist_ok=True, parents=True)
    if (d / "summary.npz").exists():
        return
    torch.set_num_threads(1)
    m, base, _, _, scale, mu = prepare(seed, panel, key)
    delta = mu - base["move"]
    _, s, v = torch.linalg.svd(delta.double(), full_matrices=False)
    q = v[s > s[0] * 1e-6].T.float().contiguous()
    random = np.linalg.qr(np.random.default_rng(26100).normal(size=q.shape))[0]
    spaces = dict(
        response=m.field.basis,
        partial=q[:, :64],
        random=random,
        full=q,
        split_centered=q,
    )
    lengths = [len(a) for a in m.chart.sections]
    for name, basis in spaces.items():
        file = d / (name + ".json")
        if file.exists():
            continue
        torch.manual_seed(seed + 25400)
        net = Separated.of(m, basis)
        data = dict(base)
        if name == "split_centered":
            data["move"] = mu
        res = fit(net, data, "cfm", seed + 25401)
        net.save(d / (name + ".pt"), scale)
        file.write_text(json.dumps(res))
        print(seed, panel, name, round(res["seconds"], 2), flush=True)
    with np.load(folder(seed, panel, key) / "validation.npz") as f:
        names = f["names"]
        x = tensor(f["source"] * math.sqrt(m.width))
        y = tensor(f["target"] * math.sqrt(m.width))
    c, offset, _ = contexts(m, names, scale)
    ref = np.load(old / str(seed) / panel / "summary.npz")
    np.testing.assert_array_equal(names, ref["names"])
    assert q.shape[1] == ref["rank"]
    result = []
    for k in arms:
        if k in spaces:
            obj, _ = Separated.load(d / (k + ".pt"))
            result.append(score(obj, x, y, c, offset, lengths, q))
        else:
            j = list(ref["arms"]).index(k)
            result.append((ref["energy"][:, j], ref["values"][:, j]))
    a, b = (np.stack(v, 1) for v in zip(*result, strict=True))
    np.savez(
        d / "summary.npz",
        names=names,
        arms=arms,
        energy=a,
        values=b,
        metrics=metrics,
        parts=parts,
    )
    print(
        "full - cfm",
        seed,
        panel,
        (b[:, 4] - b[:, 0]).mean(0)[-3:, 0].round(4),
        flush=True,
    )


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
        combine(out, arms)
