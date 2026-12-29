"""Is the extra covariance block necessary for reproducible shape differences?"""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.exp_110 import detect
from src.cli.pop_fm.score_096 import measure, metrics, out, score, seeds, setup, state
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.copula.hurdle import Hurdle
from src.nn.pop_fm.beta.completion import Reduced, covariance

dest = out.parent / "exp_114"
sizes = [0, 4, 8, 16, 24, 32, 48]
models = []


def job(arg):
    a, v, _, j = sample(arg)
    seed = arg[2]
    s = state["stats"]
    b = models[0].base
    ma, mv = measure(a, s), measure(v, s)
    za, zv = b.encode(a), b.encode(v)
    output = []
    errors = []
    C = [models[-1].restore(zv)]
    decoder = spec["readout"].decoder(b.basis, len(a), seed)
    for m in models:
        z = za[m.selection]
        c = m.restore(z)
        full = m.lift(z)
        np.testing.assert_allclose(c, b.basis.moments(full)[1], atol=2e-7)
        y = decoder.decode(full, 2)
        value = measure(y, s)
        output.append(
            [
                np.r_[score(value, w), np.mean((detect(y) - detect(x)) ** 2) ** 0.5]
                for w, x in ((ma, a), (mv, v))
            ]
        )
        errors.append(value["mean"][j] - ma["mean"][j])
        C.append(c)
    return output, errors, C


def main():
    dest.mkdir(exist_ok=True)
    setup()
    names = sorted(state["targets"])
    v = np.load(out / "validation.npz")
    assert list(v["names"]) == names
    spec["target"] = v["idx"]
    ref = PopulationCodec.load(out.parent / "exp_100/codec.npz")
    b = BlockCodec.load(out.parent / "exp_108/h3072_r16.npz", ref)
    spec["readout"] = Hurdle.load(out.parent / "exp_111/hurdle.npz")
    train = b.take(np.load(out / "train.npz")["z"][:, 0]).astype(float)
    S = (
        covariance(
            train, train[:, b.n_mean : b.depth_index], b.depth_index, b.basis.log_depth
        ).mean(0)
        * 127
        / 128
    )
    for k in sizes:
        m = Reduced.fit(b, k, S)
        m.save(dest / f"k{k}.npz")
        models.append(m)
    tasks = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "8"))) as pool:
        res = []
        for i, row in enumerate(pool.imap(job, tasks)):
            res.append(row)
            if i % 25 == 24:
                print("verified", i + 1)
    y, e, C = [
        np.array(x).reshape((6, 50) + np.shape(x[0])) for x in zip(*res, strict=True)
    ]
    assert np.isfinite(y).all()
    Q = (C - S).reshape(6, 50, len(sizes) + 1, -1)
    B = Q[:, :, 0]
    A = Q[:, :, 1:]
    hit = np.stack(
        [
            [
                cdist(x[:, j], t).argmin(1) == np.arange(50)
                for x, t in zip(A, B, strict=True)
            ]
            for j in range(len(sizes))
        ]
    )
    product = np.sum(A * B[:, :, None], axis=-1)
    center = np.sum(
        (A - A.mean(1, keepdims=True)) * (B - B.mean(1, keepdims=True))[:, :, None],
        axis=-1,
    )
    mse = np.sum((A - B[:, :, None]) ** 2, axis=-1)
    np.savez(
        dest / "scores.npz",
        names=names,
        sizes=sizes,
        metrics=metrics + ["detection_count_fraction_w2"],
        values=y,
        errors=e,
        baseline=S,
        covariances=C.astype("f"),
        hits=hit,
        product=product,
        centered=center,
        mse=mse,
    )
    a = y.mean((0, 1))
    reported = {}
    for i, k in enumerate(sizes):
        r = (a[i, 1] / a[-1, 1])[[0, 1, 5, 8, 9, 12]]
        val = center[:, :, i].mean() / center[:, :, -1].mean()
        ok = r.max() <= 1.05 and val >= 0.9
        reported[str(k)] = dict(
            width=models[i].width,
            input=a[i, 0].tolist(),
            independent=a[i, 1].tolist(),
            target=float(np.sqrt((e[:, :, i] ** 2).mean())),
            ratio=r.tolist(),
            signal=float(val),
            absolute=float(product[:, :, i].mean()),
            centered=float(center[:, :, i].mean()),
            mse=float(mse[:, :, i].mean()),
            null=float((B**2).sum(-1).mean()),
            recall=float(hit[i].mean()),
            candidate=bool(ok),
        )
        print(
            k,
            models[i].width,
            bool(ok),
            round(val, 4),
            round(hit[i].mean(), 4),
            r.round(5),
        )
    (dest / "summary.json").write_text(json.dumps(reported, indent=2))


if __name__ == "__main__":
    main()
