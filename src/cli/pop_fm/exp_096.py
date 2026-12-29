"""Fit H1 axes and population charts from the official train and validation sets."""

import json
from multiprocessing import get_context

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from src.cli.pop_fm.fit_096 import solve_one
from src.cli.pop_fm.h1 import g, groups, load, meta, out
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.full_panel import pad

data = {}
targets = {}
basis = None


def setup():
    global basis
    f = np.load(out / "axes.npz")
    basis = Basis(f["center"], np.ascontiguousarray(f["axes"]), float(f["log_depth"]))
    for role in ["train", "validation"]:
        data[role] = load(role)
        targets[role] = groups(role)


def pca(x, n, seed):
    torch.manual_seed(seed)
    mean = x.mean(0, dtype=float).astype("f")
    _, s, v = torch.pca_lowrank(
        torch.from_numpy(x - mean), q=n + 24, center=False, niter=5
    )
    print("pca", n, s[[0, n - 1]].numpy())
    return mean, v.numpy()[:, :n].copy()


def axes():
    torch.set_num_threads(6)
    c = load("train")
    ntc = np.load(out / "controls.npz")["train"]
    rows = np.concatenate(list(groups("train").values()) + [ntc])
    rng = np.random.default_rng(9610)
    a, b = rng.choice(rows, (2, 8192), replace=False)
    center, q = pca(expression(pad(c[a])), 48, 9611)
    ld = np.log(c[a].sum(1)).mean()
    mean, v = pca(expression(pad(c[b])), 50, 9612)
    directions = rng.normal(size=(50, 256))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    np.savez(
        out / "axes.npz",
        center=center,
        axes=q,
        log_depth=ld,
        encoder_rows=a,
        evaluator_rows=b,
    )
    torch.set_num_threads(1)
    # Control features are computed in chunks, without including evaluation controls.
    m = np.zeros(g)
    m2 = np.zeros(g)
    det = np.zeros(g)
    n = len(ntc)
    for s in range(0, n, 512):
        x = expression(pad(c[ntc[s : s + 512]]))
        m += x.sum(0, dtype=float)
        m2 += (x * x).sum(0, dtype=float)
        det += (x > 0).sum(0)
    m, m2, det = m / n, m2 / n, det / n
    var = np.maximum(m2 - m * m, 1e-10)
    selected = np.argsort(-var)[:200]
    prod = np.zeros((g, 200))
    points = []
    for s in range(0, n, 512):
        x = expression(pad(c[ntc[s : s + 512]]))
        points.append((x - mean) @ v[:, :10])
        x -= m.astype("f")
        prod += x.T @ x[:, selected]
    points = np.vstack(points)
    corr = prod / n / np.sqrt(np.outer(var, var[selected]))
    covariates = np.column_stack(
        (corr, m, det, np.sqrt(var), np.log1p(1000 * m), np.ones(g))
    ).astype("f")
    genes = meta("train")["genes"]
    train_genes = np.flatnonzero(np.isin(genes, list(groups("train"))))
    feat = covariates[train_genes]
    normalized = ((covariates - feat.mean(0)) / feat.std(0).clip(0.02)).clip(-5, 5)
    centers, _ = kmeans2(points, 8, iter=25, minit="++", seed=9611)
    limit = np.quantile(cdist(points, centers).min(1), 0.95)
    np.savez(
        out / "statistics.npz",
        mean=mean,
        components=v.T.copy(),
        selected=selected,
        directions=directions,
        centers=centers,
        limit=limit,
    )
    np.savez(
        out / "features.npz", genes=genes, covariates=covariates, normalized=normalized
    )
    print("axes and descriptors ready")


def collect(arg):
    role, t, i = arg
    c = data[role]
    rng = np.random.default_rng([9621, i, int(role == "train")])
    ids = targets[role][t]
    z = basis.encode(pad(c[ids]))
    if role == "validation":
        return z[None]
    return np.stack(
        [z]
        + [basis.encode(pad(c[rng.choice(ids, 128, replace=True)])) for _ in range(8)]
    )


def controls(i):
    ids = np.load(out / "controls.npz")["train"]
    rng = np.random.default_rng([9622, i])
    return basis.encode(pad(data["train"][rng.choice(ids, 128, replace=True)]))


def run():
    axes()
    setup()
    idx = {k: j for j, k in enumerate(meta("train")["genes"])}
    with get_context("fork").Pool(12) as pool:
        for role in ("train", "validation"):
            names = sorted(targets[role])
            z = np.stack(
                pool.map(
                    collect, [(role, t, i) for i, t in enumerate(names)], chunksize=1
                )
            )
            sizes = [len(targets[role][t]) for t in names]
            np.savez(
                out / f"{role}.npz",
                names=names,
                z=z,
                idx=[idx[t] for t in names],
                size=sizes,
            )
            print("summary", role, z.shape)
        draws = np.stack(pool.map(controls, range(384)))
    ids = np.load(out / "controls.npz")["train"]
    # Additivity avoids constructing an all-cells by all-genes double matrix.
    blocks = np.array_split(ids, 64)
    base = np.average(
        np.stack([basis.encode(pad(data["train"][u])) for u in blocks]),
        axis=0,
        weights=[len(u) for u in blocks],
    ).astype("f")
    np.savez(out / "base.npz", z=draws, base=base)
    a, v = [dict(np.load(out / f"{k}.npz")) for k in ["train", "validation"]]
    features = np.load(out / "features.npz")["normalized"]
    f, d, c0, c1 = solve_one(
        a["z"][:, 0],
        a["z"][:, 1:],
        a["size"],
        draws,
        base,
        v["z"][:, 0],
        a["idx"],
        v["idx"],
        features[a["idx"]],
        features[v["idx"]],
        g,
    )
    f.save(out / "flow.npz")
    np.savez(out / "cov.npz", c0=c0, c1=c1)
    (out / "selection.json").write_text(json.dumps(d, indent=2))
    print("selection", {k: v for k, v in d.items() if k != "grid"})


if __name__ == "__main__":
    run()
