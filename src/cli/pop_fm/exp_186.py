"""Unseen-condition recognition versus population size and information discarded."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_161 import load, panels, root
from src.cli.pop_fm.exp_161 import out as profiles
from src.cli.scp_fm.exp_151 import holm
from src.cli.scp_fm.exp_151 import test as permute
from src.cli.scp_fm.panel_eval import jobs
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import encode
from src.nn.pop_fm.beta.full_panel import pad

out = root.parent / "exp_186"
sizes = [32, 64, 128, 256, 384, 512]
keys = [
    "mean",
    "scaled",
    "marginal",
    "raw",
    "flow",
    "location",
    "shape",
    "tail",
    "axes",
    "other",
    "targets",
]
main = ["raw", "flow", "mean", "scaled"]
memo = {}


def maps(x):
    m = memo["model"]
    a = m.encode(x)
    u = m.coordinates(a)
    c = m.chart
    g = len(m.genes)
    z = encode(pad(x)).astype(float)
    loc = z[:g]
    var = z[2 * g : 3 * g] - loc * loc
    k = m.field.codec.model.codec.extra.shape[1]
    return [
        loc,
        loc / memo["noise"],
        np.r_[loc, z[g : 2 * g], var],
        a,
        u,
        u[: c.j + 1],
        u[c.j + 1 :],
        u[c.main :],
        u[c.start : c.j],
        u[k : c.start],
        loc[memo["idx"]],
    ]


def compute(seed):
    x = memo["cells"]
    results = {}
    for n, valid in memo["blocks"]:
        data = []
        for i in valid:
            ids = np.random.default_rng([18600, seed, i]).permutation(memo["sizes"][i])
            ind = np.stack([ids[:n], ids[-n:][::-1]])
            assert not np.intersect1d(*ind).size
            data.append([maps(y) for y in x[memo["edges"][i] + ind]])
        results[n] = np.stack(
            [
                cdist(
                    np.stack([a[k] for a, b in data]), np.stack([b[k] for a, b in data])
                )
                for k in range(len(keys))
            ]
        )
    return seed, results


def score(x):
    n = x.shape[-1]
    if x.ndim != 3 or n < 2 or x.shape[-2] != n:
        raise ValueError("Need paired distance tables")
    near, p, _ = permute(x)
    u = x.diagonal(axis1=1, axis2=2)
    noise = (u * u).mean() / 2
    other = x[:, ~np.eye(n, dtype=bool)]
    signal = ((other**2).mean() - (u**2).mean()) / 2
    ranks = (
        np.r_[
            np.sum(x < u[:, :, None], axis=2).ravel(),
            np.sum(x < u[:, None, :], axis=1).ravel(),
        ]
        + 1
    )
    return np.r_[
        near,
        p,
        ranks.mean(),
        (1 / ranks).mean(),
        u.mean(),
        other.mean(),
        signal,
        noise,
        signal / max(noise, 1.0e-12),
    ]


def run(panel, workers):
    dest = out / panel
    dest.mkdir(exist_ok=True, parents=True)
    m = load("comp5158", profiles / panel)
    _, x, idx, n, genes = partition(panel, "validation", True)
    sd = np.load(root / panel / "training.npz")["controls"][:, : len(genes)].std(
        0, dtype=float
    )
    floor = np.median(sd)
    assert floor > 0
    blocks = [(k, np.flatnonzero(n >= max(256, 2 * k))) for k in sizes]
    blocks = [(k, v) for k, v in blocks if len(v) >= 4]
    memo.update(
        model=m,
        cells=x,
        idx=idx,
        noise=np.hypot(sd, floor),
        edges=np.r_[0, np.cumsum(n)],
        sizes=n,
        blocks=blocks,
    )
    tasks = list(range(12))
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, compute, tasks))
    memo.clear()
    base = next(v for k, v in blocks if k == 128)
    full = max(k for k, v in blocks if len(v) == len(base))
    dists = {k: np.stack([data[i][k] for i in tasks], axis=1) for k, v in blocks}
    summary = []
    primary = []
    for k, v in blocks:
        ix = np.searchsorted(base, v)
        now = dists[k]
        matched = dists[128][:, :, ix, :][:, :, :, ix]
        if k == 128:
            np.testing.assert_array_equal(now, matched)
        z = np.stack([score(y) for y in now])
        r = np.stack([score(y) for y in matched])
        np.savez(
            dest / f"{k}.npz",
            distance=now,
            paired=matched,
            scores=z,
            reference=r,
            names=genes[idx[v]],
            keys=keys,
            sd_floor=floor,
        )
        if k in {128, full}:
            for t in main:
                primary.append((panel, k, t, *z[keys.index(t), :2]))
        print(panel, k, len(v), z[:, 0].round(4))
        summary.append(
            dict(n=k, valid=len(v), max_complete=full, hits=z[:, 0].tolist())
        )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    return primary


if __name__ == "__main__":
    t = [
        v for panel in ["H1", *panels] for v in run(panel, int(os.getenv("WORKERS", 6)))
    ]
    result = [
        dict(panel=s, n=n, key=k, hit=float(h), p=float(v), adjusted=float(u))
        for (s, n, k, h, v), u in zip(
            t, holm(np.array([v[-1] for v in t])), strict=True
        )
    ]
    (out / "holm.json").write_text(json.dumps(result, indent=2))
    print("corrected", len(t))
