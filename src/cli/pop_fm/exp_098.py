"""Conditional-free gene subset plus state projections. No target feature at decoding."""

import json
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.score_096 import (
    g,
    measure,
    metrics,
    out,
    score,
    seeds,
    setup,
    state,
)
from src.nn.pop_fm.beta.full_panel import Decoder, pad
from src.nn.pop_fm.beta.imputation import Readout

dest = out.parent / "exp_098"
sizes = [512, 2048, 4096, 8192, 12288]
spec = {}


def design(mean, tail):
    b = state["basis"]
    q = (mean - b.center) @ b.axes
    ld = tail[..., :2].astype(float).copy()
    ld[..., 1] -= 2 * b.log_depth * ld[..., 0]
    return np.concatenate((q, ld), axis=-1)


def train():
    dest.mkdir(exist_ok=True)
    m = Readout.load(out.parent / "exp_097/readout_1.npz")
    f = np.load(out / "train.npz")["z"].reshape(-1, 3 * g + 1226)
    y = f[:, :g].astype(float)
    ix = np.argsort(-y.var(0))
    u = design(y, f[:, 3 * g :])
    mean = u.mean(0)
    sd = u.std(0).clip(1e-6)
    x = (u - mean) / sd
    avg = y.mean(0)
    coef = np.linalg.solve(
        x.T @ x + np.eye(x.shape[1]) * len(x) * 0.002, x.T @ (y - avg)
    )
    spec.update(readout=m, indices=ix, mean=mean, sd=sd, avg=avg, coef=coef)
    np.savez(dest / "axes.npz", **{k: v for k, v in spec.items() if k != "readout"})


def job(arg):
    ci, t, seed, r = arg
    ids = state["targets"][t]
    n = min(128, len(ids) // 2)
    rng = np.random.default_rng([9630, ci, seed, r])
    ia, ib = rng.choice(ids, (2, n), replace=False)
    a, v = state["ref"][ia], state["ref"][ib]
    b = state["basis"]
    s = state["stats"]
    ma, mv = [measure(u, s) for u in (a, v)]
    pair = np.stack([b.encode(pad(z)) for z in (a, v)])
    bank = state["c"][rng.choice(state["ntc"]["train"], n, replace=False)]
    decoder = Decoder(b, bank, seed)
    obs = pair[:, :g]
    tail = pair[:, 3 * g :]
    u = design(obs, tail)
    inferred = spec["avg"] + ((u[0] - spec["mean"]) / spec["sd"]) @ spec["coef"]
    model = spec["readout"]
    j = spec["target"][ci]
    result = []
    target = []
    for k in sizes + [g, g + 1]:
        ix = spec["indices"][:k]
        m = inferred.clip(0, 9.211)
        m[ix] = obs[0, ix]
        # Only the chosen mean subset and the projection/depth statistics are retained.
        code = model.expand(np.r_[m, tail[0]]) if k <= g else pair[0]
        y = decoder.decode(code, 2)
        p = measure(y, s)
        result.append([score(p, z) for z in (ma, mv)])
        missing = spec["indices"][k:]
        err = p["mean"] - ma["mean"]
        target.append(
            [
                err[j],
                np.sqrt(np.mean(err[missing] ** 2)) if len(missing) else 0,
                np.sqrt(np.mean(err[ix] ** 2)),
                j in ix,
                p["mean"][j],
                ma["mean"][j],
                mv["mean"][j],
            ]
        )
    return result, target, obs, tail


def main():
    setup()
    train()
    names = sorted(state["targets"])
    a = np.load(out / "validation.npz")
    assert np.array_equal(a["names"], names)
    spec["target"] = a["idx"]
    jobs = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(15) as pool:
        values = []
        for z in pool.imap(job, jobs):
            values.append(z)
            if len(values) % 50 == 0:
                print("scored", len(values))
    v, y, obs, tail = [
        np.array(t).reshape((6, 50) + np.shape(t[0])) for t in zip(*values, strict=True)
    ]
    prev = np.load(out.parent / "exp_097/validation.npz")
    np.testing.assert_allclose(v[:, :, -2:], prev["values"][:, :, [1, 5]], atol=1e-6)
    recalls = []
    for k in sizes + [g]:
        idx = spec["indices"][:k]
        # Exact means and moments. The 48 projected means recover from the retained subset only when k=g.
        z = spec["readout"].geometry(np.concatenate((obs, tail), axis=-1))
        z = np.concatenate((z[..., idx], z[..., g:]), axis=-1)
        recalls.append(
            np.stack([cdist(r[:, 0], r[:, 1]).argmin(1) == np.arange(50) for r in z])
        )
    hits = np.stack(recalls)
    np.savez(
        dest / "scores.npz",
        values=v,
        diagnostics=y,
        hits=hits,
        names=names,
        metrics=metrics,
    )
    err = np.sqrt(np.mean(y[:, :, :, 0] ** 2, axis=(0, 1)))
    noise = np.sqrt(np.mean((y[:, :, 0, 5] - y[:, :, 0, 6]) ** 2))
    m = v.mean((0, 1))[:, 1]
    columns = [0, 1, 2, 3, 4, 5, 8, 9, 10]
    ratio = m[:, columns] / m[-1, columns]
    recall = hits.mean((1, 2))
    allowed = (
        (recall >= np.load(out / "scores.npz")["hits"][0].mean() - 0.03)
        & (ratio[:-1].max(1) <= 1.1)
        & (err[:-1] <= 1.2 * noise)
    )
    for j, k in enumerate(sizes + [g, g + 1]):
        print(k, m[j].round(5), np.round(err[j], 4), y[:, :, j, 3].mean())
    print("observed", noise, "recall", recall, "accepted", allowed)
    report = dict(
        error=err.tolist(),
        noise=float(noise),
        ratio=ratio.tolist(),
        recall=recall.tolist(),
        retained=y[:, :, :, 3].mean((0, 1)).tolist(),
        accepted=allowed.tolist(),
        scores=m.tolist(),
        metrics=metrics,
    )
    (dest / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
