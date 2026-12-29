"""Select estimators of native distribution summaries strictly inside the training split."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_184 import load, panels, partition, profiles, root
from src.cli.scp_fm.exp_184 import out as base
from src.nn.pop_fm.beta.completion import covariance
from src.nn.sc_fm.fingerprints import Inputs, channels, control_bank, grid, weights
from src.nn.sc_fm.nu_condition import predict

out = root.parent / "exp_196"
memo = {}
keys = [
    "mean",
    "detected",
    "variance",
    "covariance",
    "local",
    "composition",
    "depth",
    "scores",
]


def outcomes(m, full, high, profile, sizes):
    b = m.field.codec.model.codec
    g = len(b.avg)
    z = b.take(full).astype(float)
    j = b.depth_index
    loc = z[..., b.n_mean : j]
    cov = covariance(z, loc, j, b.basis.log_depth)
    n = np.asarray(sizes, dtype=float)
    cov *= (n / (n - 1))[:, None, None]
    return [
        *channels(full, g, n).transpose(2, 0, 1),
        cov.reshape(len(n), -1),
        high.astype(float),
        profile.astype(float),
        z[:, j : j + 1],
        loc,
    ]


def prepare(panel, d):
    bg, _, idx, sizes, genes = partition(panel, "train", False)
    m = load("base", base / panel)
    b = m.field.codec.model.codec
    np.testing.assert_array_equal(m.genes, genes)
    np.testing.assert_array_equal(m.field.codec.model.train["idx"], idx)
    t = np.load(root / panel / "training.npz")
    h = np.load(profiles / panel / "table_composition.npz")
    f = t["full"][:, 0].copy()
    targets = outcomes(m, f, t["high"][:, 0], h["full"][:, 0], sizes)
    ref = channels(t["controls"], len(genes), 128).mean(0)
    ref[:, 0] = m.field.codec.model.baseline
    inp = Inputs(
        idx,
        channels(f, len(genes), sizes) - ref,
        sizes,
        *control_bank(bg[t["factor_rows"]], b),
    )
    inp.save(d / "inputs.npz")
    for i in range(3):
        targets[i][np.arange(len(idx)), idx] = ref[idx, i]
    np.savez(
        d / "outputs.npz",
        **dict(zip(keys, targets, strict=True)),
        weights=t["weights"],
        names=genes[idx],
    )
    return inp, targets, t["weights"]


def loss_matrix(op, gram):
    y = op.reshape(-1, op.shape[-1])
    v = ((y @ gram) * y).sum(1)
    return v.reshape(op.shape[:-1])


def fit(query):
    info = memo["inputs"]
    n = len(info.idx)
    fit = np.setdiff1d(np.arange(n), query)
    inp = info.select(fit)
    genes = info.idx[query]
    spec = memo["spec"]
    x = weights(inp, genes, spec)
    old = predict(
        None,
        inp.contrast[..., 0],
        inp.idx,
        memo["targets"][-1][fit] - memo["targets"][-1][fit].mean(0),
        genes,
        "profile",
        "linear",
        3.0,
    )
    np.testing.assert_allclose(x[1] @ memo["targets"][-1][fit], 0.5 * old, atol=1.0e-7)
    w = memo["w"][fit]
    a = np.zeros((*x.shape[:2], n))
    a[:, :, fit] = x + w / w.sum()
    a[:, np.arange(len(query)), query] = -1
    np.testing.assert_allclose(a.sum(2), 0.0, atol=1.0e-6)
    v = []
    for i, g in enumerate(memo["grams"]):
        s = loss_matrix(a, g)
        if i < 3:
            # A held intervention's own gene is removed even from its error.
            pred = np.einsum("bqn,nq->bq", a, memo["targets"][i][:, genes])
            s -= pred**2
        v.append(s)
    val = np.stack(v, -1)
    assert np.min(val) >= -1.0e-8 and np.isfinite(val).all()
    return query, val


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    info, targets, w = prepare(panel, d)
    spec = grid()
    n = len(info.idx)
    y = [v.astype(float) - v.mean(0, dtype=float) for v in targets]
    memo.update(inputs=info, targets=y, w=w, grams=[t @ t.T for t in y], spec=spec)
    print(panel, "inputs", len(spec), [t.shape[1] for t in targets])
    values = np.full((3, len(spec), n, len(keys)), np.nan)
    ids = np.full((3, n), -1)
    with get_context("fork").Pool(workers) as pool:
        for r in range(3):
            folds = np.array_split(np.random.default_rng(19601 + r).permutation(n), 5)
            for k, (query, v) in enumerate(pool.map(fit, folds)):
                values[r][:, query] = v
                ids[r, query] = k
    memo.clear()
    assert np.min(ids) >= 0 and np.isfinite(values).all()
    np.savez_compressed(
        d / "cv.npz", values=values, arms=list(spec), keys=keys, folds=ids
    )
    score = values.mean((0, 2))
    loss = aggregate(score / score[:1])
    print(panel, "old", loss[1], "best", list(spec)[np.argmin(loss)], loss.min())
    return score


def aggregate(r):
    return (r[..., 0] + r[..., 1:3].mean(-1) + r[..., 3:6].mean(-1)) / 3.0


def decide(scores):
    spec = grid()
    ratio = scores / scores[:, :1].clip(1.0e-12)
    p = aggregate(ratio)
    ok = (p <= 1.02).all(0)
    v = p.mean(0)
    best = np.argmin(np.where(ok, v, np.inf))
    nonempty = (
        1 + np.argmin(np.where(ok[1:], v[1:], np.inf))
        if ok[1:].any()
        else 1 + np.argmin(v[1:])
    )
    return dict(
        spec=spec,
        arms=list(spec),
        loss=v.tolist(),
        by_panel=p.tolist(),
        allowed=ok.tolist(),
        best=list(spec)[best],
        alternative=list(spec)[nonempty],
    )


if __name__ == "__main__":
    work = int(os.getenv("WORKERS", 2))
    v = np.stack([run(k, work) for k in ["H1", *panels]])
    res = decide(v)
    (out / "decision.json").write_text(json.dumps(res, indent=2))
    print(res["best"], res["alternative"])
