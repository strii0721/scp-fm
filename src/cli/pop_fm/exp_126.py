"""Measure the geometry of both additive and actual velocity coordinates, without decoding."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.cli.pop_fm.score_096 import out as prep
from src.cli.pop_fm.score_096 import seeds, setup, state
from src.cli.scp_fm.exp_124 import widths
from src.evaluation.pop_fm.metrics.pop_w2 import full_w2
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.tau import logratio
from src.nn.scp_fm.upsilon import Upsilon

out = prep.parent / "exp_126"
data = {}
ref_names = ["w2", "centered_w2", "sw2", "centered_sw2"]


def distances(x):
    v = np.asarray(x, dtype=float)
    return cdist(v.reshape(len(v), -1), v.reshape(len(v), -1))


def reference(x, means, projected):
    k, n, g = x.shape
    w = np.zeros((k, k))
    a = x.reshape(-1, g).astype(float)
    length = np.einsum("ij,ij->i", a, a)
    for i in range(k - 1):
        u = slice(i * n, (i + 1) * n)
        v = slice((i + 1) * n, None)
        c = length[u, None] + length[None, v] - 2 * (a[u] @ a[v].T)
        for offset, row in enumerate(c.reshape(n, -1, n).transpose(1, 0, 2)):
            j = i + 1 + offset
            idx = linear_sum_assignment(row)
            w[j, i] = w[i, j] = np.mean(row[idx])
    np.testing.assert_allclose(np.sqrt(w[0, 1]), full_w2(x[:1], x[1:2])[0], atol=1e-7)
    z = np.asarray(projected)
    w0 = distances(means) ** 2
    result = np.stack(
        [
            np.sqrt(w),
            np.sqrt((w - w0).clip(0)),
            distances(z) / np.sqrt(n * z.shape[-1]),
            distances(z - z.mean(1, keepdims=True)) / np.sqrt(n * z.shape[-1]),
        ]
    )
    return result


def centered(z, m):
    u = z.astype(float, copy=True)
    j = m.model.codec.depth_index
    u[..., j + 1] -= 2 * m.model.cross.ld * u[..., j]
    return u


def flow(z, m):
    j = m.model.chart.width
    a = m.model.flow.coordinates(m.model.chart.convert(z[..., :j]))
    return np.concatenate([a, logratio(z[..., j:]) - m.shape.initial], axis=-1)


def scalers(z, m):
    b = m.model.codec
    j = b.depth_index
    blocks = np.split(np.arange(m.width), [b.n_mean, j, j + 2, m.model.chart.width])
    items = []
    for x, weights in [
        (centered(z, m), [1.0, 0.2, 0.01, 0.04, 0.04]),
        (flow(z, m), [1.0] * 5),
    ]:
        scale = np.ones(x.shape[-1])
        for w, idx in zip(weights, blocks, strict=True):
            scale[idx] = np.sqrt(w / np.var(x[:, idx], axis=0).sum().clip(1e-10))
        items.append(scale)
    return items


def coords(m, z):
    b = m.model.codec
    j = m.model.chart.width
    a, f = data["scales"][m.width]
    v = flow(z, m)
    r = m.model.cross.expand(z[..., :j])
    return dict(
        raw=z,
        scaled=centered(z, m) * a,
        velocity=v,
        balanced=v * f,
        related=v[..., :j] @ m.model.flow.basis,
        restored=b.restore_mean(r),
        covariance=m.model.cross.matrix(z[..., :j]),
        histogram=z[..., j:],
    )


def observe(keys, draws, n, side):
    models = data["models"]
    m = models[5860]
    s = state["stats"]
    samples = np.empty((len(keys), n, len(m.genes)), dtype="f")
    means = []
    projections = []
    tails = []
    hists = []
    for i, k in enumerate(keys):
        counts = state["ref"][draws[i][side]]
        samples[i] = expression(pad(counts))
        means.append(samples[i].mean(0, dtype=float))
        projections.append(
            np.sort(
                ((samples[i] - s["mean"]) @ s["components"].T).astype(float)
                @ s["directions"],
                0,
            )
        )
        x = m.model.codec.encode(counts)
        tails.append(x[m.model.codec.depth_index :])
        hists.append(m.hist.encode(counts))
    means = np.stack(means)
    obs = dict(full=means, untargeted=means[:, data["mask"]])
    for width, model in models.items():
        code = model.model.cross.take(model.model.codec.combine(means, np.stack(tails)))
        z = np.column_stack((code, np.array(hists)))
        for kind, y in coords(model, z).items():
            obs[f"{width}_{kind}"] = y.reshape(len(keys), -1)
            if kind == "restored":
                obs[f"{width}_untargeted"] = y[:, data["mask"]]
    return obs, reference(samples, means, projections)


def concordance(a, b):
    # For each anchor compare every unordered pair of distinct, non-self candidates.
    # The last two axes of each input are queries and candidates.
    n = a.shape[-1]
    i, j = np.triu_indices(n, 1)
    rows = []
    for k in range(n):
        mask = (i != k) & (j != k)

        def signs(x):
            return np.sign(x[..., k, i[mask]] - x[..., k, j[mask]])

        rows.append(
            0.5 + 0.5 * np.mean(signs(a)[..., None, :] * signs(b)[None, ...], axis=-1)
        )
    return np.stack(rows, -1)


def job(task):
    n, seed, r = task
    keys = [k for k, y in state["targets"].items() if len(y) >= 2 * n]
    draws = [
        np.random.default_rng([12601, i, n, seed, r]).choice(
            state["targets"][k], size=(2, n), replace=False
        )
        for i, k in enumerate(keys)
    ]
    a, r0 = observe(keys, draws, n, 0)
    b, r1 = observe(keys, draws, n, 1)
    dist = np.stack([cdist(a[t], b[t]) for t in a])
    truth = np.arange(len(keys))
    hit = 0.5 * ((dist.argmin(1) == truth).astype(float) + (dist.argmin(2) == truth))
    d0, d1 = [np.stack([distances(x[k]) for k in a]) for x in (a, b)]
    same = 0.5 * (concordance(d0, r0) + concordance(d1, r1))
    other = 0.5 * (concordance(d0, r1) + concordance(d1, r0))
    repeat = concordance(r0, r1)
    return n, seed, r, keys, list(a), hit, same, other, repeat, [r0, r1]


def stability(i):
    m = data["models"][5860]
    rng = np.random.default_rng([12611, i])
    if i < 6:
        ref = state["c"][rng.choice(state["ntc"]["train"], 128, replace=False)]
    else:
        k = list(state["targets"])[i - 6]
        ids = state["targets"][k]
        ref = state["ref"][rng.choice(ids, min(128, len(ids)), replace=False)]
    linear, balanced = data["scales"][m.width]

    def states(q):
        return [centered(q, m) * linear, flow(q, m) * balanced]

    z = m.encode(ref)
    one = np.stack([m.encode(x[None]) for x in ref]).astype(float)
    delta = [
        abs(other - z).max()
        for other in (m.encode(ref[::-1]), m.encode(np.vstack((ref, ref))), one.mean(0))
    ]
    overall = states(z)
    variance = np.var(centered(one, m) * linear, axis=0).sum()
    results = []
    for n in [8, 16, 32, 64, 128, 256, 512]:
        weights = rng.multinomial(n, np.ones(len(ref)) / len(ref), size=96)
        y = states(weights @ one / n)
        record = []
        for q, target in zip(y, overall, strict=True):
            mse = np.sum((q - target) ** 2, 1).mean()
            offset = np.sum((q.mean(0) - target) ** 2)
            variance_draw = np.sum(np.var(q, axis=0, ddof=1))
            record.extend([mse, offset - variance_draw / len(q), variance_draw])
        results.append([n, variance / n, *record])
    return np.array(results), delta


def run(role, dest, workers=6):
    setup(role)
    dest.mkdir(exist_ok=True, parents=True)
    data.update(models={}, scales={})
    control = np.load(prep / "base.npz")["z"]
    hist = np.load(prep.parent / "exp_116/training.npz")["controls"]
    for width in widths:
        m = Upsilon.load(prep.parent / f"exp_124/{width}")
        z = np.column_stack([m.model.cross.take(m.model.codec.take(control)), hist])
        data["models"][width] = m
        data["scales"][width] = scalers(z, m)
    data["mask"] = ~np.isin(m.genes, list(state["targets"]))
    jobs = [(n, seed, r) for n in [32, 128] for seed in seeds for r in [0, 1]]
    summary = {}
    with get_context("fork").Pool(workers) as pool:
        trials, delta = [
            np.array(x) for x in zip(*pool.map(stability, range(18)), strict=True)
        ]
        np.savez(dest / "stability.npz", trials=trials, delta=delta)
        print("scaling", trials.mean(0).round(6), "max errors", np.max(delta, 0))
        results = {}
        for n, seed, r, keys, labels, *row in pool.imap_unordered(job, jobs):
            results.setdefault(n, {})[(seed, r)] = row
            print("done", n, seed, r)
            if len(results[n]) == 6:
                ordered = [results[n][k] for k in sorted(results[n])]
                hit, same, other, repeat, real = [
                    np.stack(a) for a in zip(*ordered, strict=True)
                ]
                np.savez(
                    dest / f"n{n}.npz",
                    names=keys,
                    arms=labels,
                    refs=ref_names,
                    hits=hit,
                    same=same,
                    independent=other,
                    repeat=repeat,
                    real=real,
                )
                avg = dict(
                    repeat=np.diag(repeat.mean((0, -1))).tolist(), groups=len(keys)
                )
                for j, k in enumerate(labels):
                    avg[k] = dict(
                        recall=float(hit[:, j].mean()),
                        same=same[:, j].mean((0, -1)).tolist(),
                        independent=other[:, j].mean((0, -1)).tolist(),
                    )
                    if k.startswith("5860") or "_" not in k:
                        print(
                            n,
                            k,
                            np.round(
                                [
                                    avg[k]["recall"],
                                    *avg[k]["same"],
                                    *avg[k]["independent"],
                                ],
                                4,
                            ),
                        )
                summary[n] = avg
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run("validation", out, workers=int(os.getenv("WORKERS", "6")))
