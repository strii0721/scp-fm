"""Recovery from additive projections. Reuse fixed, disjoint H1 validation groups."""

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
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec, inverse

dest = out.parent / "exp_107"
ranks = [8, 16, 24, 32, 40, 48]
models = {}
spec = {}


def stress(m):
    rng = np.random.default_rng(10704)
    test = []
    for n in [0, 1, 2, 4, 8]:
        x = rng.normal(size=(2048, 64))
        ix = rng.random(x.shape).argsort(1)[:, :n]
        x[np.arange(len(x))[:, None], ix] -= 16
        z = x @ m.upper.T
        for corrected in [False, True]:
            a = inverse(z, m.upper, corrected)
            t = (a - x) ** 2
            spike = (
                float(np.sqrt(np.take_along_axis(t, ix, axis=1).mean())) if n else None
            )
            test.append([n, corrected, float(np.sqrt(t.mean())), spike])
    return test


def train():
    dest.mkdir(exist_ok=True)
    ref = PopulationCodec.load(out.parent / "exp_100/codec.npz")
    c = np.load(out / "base.npz")
    spec["target"] = np.load(out / "validation.npz")["idx"]
    test = {}
    for rank in ranks:
        m = BlockCodec.fit(ref, c["base"], c["z"], rank)
        m.save(dest / f"r{rank}.npz")
        models[rank] = m
        test[str(rank)] = {"width": m.width, "spikes": stress(m)}
    (dest / "stress.json").write_text(json.dumps(test, indent=2))


def sample(arg):
    ci, t, seed, r = arg
    ids = state["targets"][t]
    n = min(128, len(ids) // 2)
    rng = np.random.default_rng([9630, ci, seed, r])
    i, j = rng.choice(ids, (2, n), replace=False)
    a = state["ref"][i]
    v = state["ref"][j]
    bank = state["c"][rng.choice(state["ntc"]["train"], n, replace=False)]
    return a, v, bank, spec["target"][ci]


def screen(arg):
    a, v, bank, j = sample(arg)
    pair = np.stack([state["basis"].encode(pad(u)) for u in (a, v)])
    results = []
    for rank, b in models.items():
        z = b.take(pair)
        diagnostics = []
        for flag in [False, True]:
            u = b.restore_mean(z, flag)
            delta = u - pair[:, :g]
            diagnostics.append(
                [
                    delta[0, j],
                    np.linalg.norm(delta[0]),
                    pair[0, j] - pair[1, j],
                    np.quantile(abs(delta[0]), 0.999),
                ]
            )
        results.append(diagnostics)
    return results


def job(arg):
    ci, t, seed, r = arg
    a, v, bank, j = sample(arg)
    s = state["stats"]
    ma, mv = [measure(u, s) for u in [a, v]]
    decoder = models[8].ref.decoder(bank, seed)
    za, zv = [state["basis"].encode(pad(u)) for u in (a, v)]
    result = []
    target = []
    coords = []
    for rank in spec["selected"]:
        b = models[rank]
        x = b.encode(a)
        y = b.encode(v)
        np.testing.assert_allclose(x, b.take(za), atol=5e-5, rtol=1e-5)
        # Each rank uses training-only scaling within each block.
        coords.append(np.stack([x, y]))
        for correct in [False, True]:
            ans = decoder.decode(b.lift(x, correct), 2)
            value = measure(ans, s)
            diff = value["mean"] - ma["mean"]
            order = np.argsort(abs(ma["mean"] - b.ref.avg))[::-1]
            target.append(
                [
                    diff[j],
                    ma["mean"][j] - mv["mean"][j],
                    np.linalg.norm(diff[order[:50]]),
                    np.max(abs(diff)),
                    ma["mean"][j],
                    value["mean"][j],
                ]
            )
            result.append([score(value, t) for t in (ma, mv)])
    return np.stack(result), np.stack(target), coords


def geometry(b, z, ctrl):
    q = b.take(ctrl).astype(float)
    r = z.astype(float)
    for x in [r, q]:
        x[..., b.depth_index + 1] -= 2 * b.basis.log_depth * x[..., b.depth_index]
    for block, w in zip(
        np.split(np.arange(b.width), [b.n_mean, b.depth_index, b.depth_index + 2]),
        [1, 0.2, 0.01, 0.04],
        strict=True,
    ):
        r[..., block] *= np.sqrt(w / max(1e-10, q[:, block].var(0).sum()))
    return r


def main():
    setup()
    train()
    names = sorted(state["targets"])
    assert list(np.load(out / "validation.npz")["names"]) == names
    jobs = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(12) as pool:
        x = np.stack(pool.map(screen, jobs))
    np.save(dest / "screen.npy", x)
    err = np.sqrt(np.mean(x**2, axis=0))
    print("screen", err.round(5))
    # Bracket the smallest potentially competitive inverse. Always include 48.
    ok = np.flatnonzero(err[:, 1, 0] <= 1.2 * err[0, 0, 2])
    j = int(ok[0]) if len(ok) else len(ranks) - 1
    sel = sorted(set(ranks[max(0, j - 1) : j + 2] + [48]))
    spec["selected"] = sel
    print("compare", sel)
    with get_context("fork").Pool(12) as pool:
        results = []
        for idx, row in enumerate(pool.imap(job, jobs)):
            results.append(row)
            if (idx + 1) % 50 == 0:
                print("predicted", idx + 1)
    c = np.load(out / "base.npz")["z"]
    values, diag, coord = zip(*results, strict=True)
    y = np.array(values).reshape(6, 50, 2 * len(sel), 2, -1)
    d = np.array(diag).reshape(6, 50, 2 * len(sel), -1)
    hits = []
    for i, rank in enumerate(sel):
        z = np.stack([z[i] for z in coord]).reshape(6, 50, 2, -1)
        h = geometry(models[rank], z, c)
        hits.append(
            [cdist(pair[:, 0], pair[:, 1]).argmin(1) == np.arange(50) for pair in h]
        )
    hits = np.array(hits)
    arms = [f"{k}_{v}" for k in sel for v in ["linear", "corrected"]]
    assert np.isfinite(y).all() and np.isfinite(d).all()
    np.savez(
        dest / "scores.npz",
        names=names,
        arms=arms,
        metrics=metrics,
        values=y,
        diagnostics=d,
        hits=hits,
    )
    summary = {}
    v = np.load(out.parent / "exp_099/scores.npz")["values"][:, :, -1, 1].mean((0, 1))
    threshold = np.load(out / "scores.npz")["hits"][0].mean() - 0.03
    noise = np.sqrt(np.mean(d[:, :, 0, 1] ** 2))
    for i, arm in enumerate(arms):
        a = y[:, :, i].mean((0, 1))
        ratio = (a[1] / v)[[0, 1, 2, 3, 4, 5, 8, 9, 10]]
        recall = hits[i // 2].mean()
        error = np.sqrt(np.mean(d[:, :, i, 0] ** 2))
        good = bool(
            ratio.max() <= 1.10 and recall >= threshold and error <= 1.2 * noise
        )
        summary[arm] = dict(
            input=a[0].tolist(),
            independent=a[1].tolist(),
            ratio=ratio.tolist(),
            error=float(error),
            noise=float(noise),
            recall=float(recall),
            ok=good,
            width=models[sel[i // 2]].width,
        )
        print(
            arm,
            good,
            round(recall, 5),
            round(error, 5),
            round(ratio.max(), 5),
            a[1, :5].round(5),
        )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
