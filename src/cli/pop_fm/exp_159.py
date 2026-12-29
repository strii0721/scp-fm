"""Training-only acquisition and readout diagnostics of count composition fields."""

import os
from multiprocessing import get_context

import numpy as np
import torch
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_157 import (
    assets,
    cfg,
    coefs,
    continuous,
    fitted,
    load_lines,
)
from src.cli.pop_fm.exp_157 import out as past
from src.data.pop_fm.encoder_simulation import balanced_masks, simulate
from src.evaluation.pop_fm.encoder.metrics import nearest
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.compact.composition import Composition, groups, names
from src.nn.pop_fm.beta.coordinates import sphere

out = past.parent / "exp_159"
memo = {}
variants = {**groups, **{"single_" + n: (i,) for i, n in enumerate(names)}}
assert len(variants) == len(groups) + len(names)
wt = (0.04, 0.16)
labels = ["base"] + [
    s + k for k in variants for s in ("only_", "joint_04_", "joint_16_")
]


def distances(t, z, l, delta):
    a = sphere(z).reshape(-1, 2, l, len(names), 32)
    r = t.reshape(-1, 2, l, t.shape[-1])
    main = np.stack([cdist(u, v, "sqeuclidean") for u, v in r])
    d = np.stack(
        [
            [cdist(u[:, j], v[:, j], "sqeuclidean") for j in range(len(names))]
            for u, v in a
        ]
    )
    total = [main]
    for ix in variants.values():
        add = d[:, ix].sum(1) / delta[list(ix)].sum().clip(1.0e-12)
        total.append(add)
        total.extend([main + weight * add for weight in wt])
    return nearest(np.stack(total))


def evaluate(item):
    li, j = item
    c, bank, sub, delta, samp, masks = memo[li]
    x = expression(c[samp[j]])
    raw = simulate(
        torch.from_numpy(x).double()[None],
        torch.from_numpy(masks[j : j + 1]),
        coefs["retrieval"],
    )[0].numpy()
    y = raw.reshape(-1, *raw.shape[-2:])
    z = np.stack([sub.encode(u) for u in y])
    t = continuous(bank, y)[3]
    scores = distances(t, z, raw.shape[2], delta).mean(-1)
    real = sub.values(x)
    e = (sub.quantiles(sub.profile(real), len(x)) - np.sort(real, axis=0)) / sub.scale
    q = np.stack([np.sqrt((e * e).mean(0)), np.mean(abs(e), axis=0)])
    return li, j, scores, q


def setup(li, line):
    bank, c = assets(line)
    m = bank["g8_l128"]
    nm = fitted / line.name
    rows = np.load(nm / "rows.npz")
    ctrl = rows["control"]
    train = rows["fit"]
    b = m.field.codec.model.codec.basis
    t = expression(c[ctrl])
    sub = Composition.fit(t, b.center[:-1], tuple(range(len(names))))
    sub.save(out / f"profile_{li}.npz")
    v = sub.values(t)
    rng = np.random.default_rng([15901, li])
    group = np.stack(
        [sub.profile(v[rng.integers(len(v), size=128)]) for _ in range(384)]
    )
    delta = sphere(group).var(0).reshape(len(names), 32).sum(-1)
    edges = np.r_[0, rows["sizes"].cumsum()]
    order = rng.permutation(len(edges) - 1)
    draws = []
    dual = []
    for j in order:
        ix = train[edges[j] : edges[j + 1]]
        if len(ix) >= 128 and len(draws) < 128:
            draws.extend([rng.choice(ix, 128, replace=False) for _ in range(2)])
        if len(ix) >= 256 and len(dual) < 64:
            dual.append(rng.choice(ix, (2, 128), replace=False))
    dual = np.array(dual)
    if len(dual) >= 3:
        ids = dual.transpose(1, 0, 2).reshape(-1, 128)
        z = np.stack([sub.encode(expression(c[h])) for h in ids])
        a = m.coordinates(np.stack([m.encode(c[h]) for h in ids]))
        real = distances(a, z, len(dual), delta)[:, 0]
    else:
        real = np.empty((len(labels), 0))
    masks = balanced_masks(rng, len(draws), len(sub.center))
    memo[li] = (c, {k: bank[k] for k in ["psi", "g8_l128"]}, sub, delta, draws, masks)
    print(li, len(dual), len(draws), delta.round(4))
    return [(li, i) for i in range(len(draws))], dict(
        draws=np.array(draws), real=real, dual=dual, delta=delta
    )


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    todo = []
    entries = []
    for li, line in enumerate(load_lines(cfg)):
        items, stage = setup(li, line)
        entries.append(stage)
        todo.extend(items)
    with get_context("fork").Pool(int(os.getenv("WORKERS", 4))) as pool:
        results = list(pool.imap(evaluate, todo))
    tables = []
    for li, d in enumerate(entries):
        sim = np.stack([v for i, j, v, e in results if i == li])
        err = np.stack([e for i, j, v, e in results if i == li])
        np.savez(
            out / f"diagnostics_{li}.npz",
            labels=labels,
            names=names,
            simulation=sim,
            errors=err,
            **d,
        )
        tables.append(np.column_stack([sim.mean(0), d["real"].mean(1)]))
        print(li, "errors", err.mean(0)[0].round(3))
    for k, t in zip(labels, np.nanmean(tables, axis=0), strict=True):
        print(k, t.round(5), flush=True)
