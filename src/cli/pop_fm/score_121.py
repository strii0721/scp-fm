"""Cross-check short codes without informing the encoder or decoder of any target."""

import json
import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_107 import geometry, sample, spec
from src.cli.pop_fm.exp_115 import compare
from src.cli.pop_fm.exp_121 import out
from src.cli.pop_fm.score_096 import measure, metrics, seeds, state
from src.cli.pop_fm.score_096 import out as prep
from src.cli.pop_fm.score_118 import covariance, fit_inputs
from src.nn.pop_fm.beta.sparse import SparseCodec, posterior
from src.nn.scp_fm.log_chart import aligned_lift


def stress(b):
    op = b.upper
    rng = np.random.default_rng(12121)
    n = op.shape[1]
    items = []
    for k in [1, 2, 4, 8]:
        ix = rng.random((512, n)).argsort(1)[:, :k]
        for d in [6, 12, 24, 36]:
            x = rng.normal(size=(512, n))
            x[np.arange(len(x))[:, None], ix] -= d
            z = x @ op.T
            y = posterior(z, op, np.full_like(x, d / 0.9))
            np.testing.assert_allclose(y @ op.T, z, atol=1e-7)
            err = np.sqrt(np.mean(np.take_along_axis((y - x) ** 2, ix, axis=1)))
            hit = (np.take_along_axis(y.argsort(1).argsort(1), ix, axis=1) < k).mean()
            items.append([k, d, float(hit), float(err)])
    return items


def job(arg):
    a, v, _, ix = sample(arg)
    t = spec["tau"]
    s = state["stats"]
    j = arg[2]
    ma, mv = measure(a, s), measure(v, s)
    d = t.hist.decoder(t.readout, t.model.codec.basis, t.hist.encode(a), len(a), j)
    z = t.model.codec.encode(a)
    C = covariance(t.model.codec, z)
    m, n = ma["mean"], mv["mean"]
    tail = z[t.model.codec.depth_index :]
    values = []
    extra = []
    av = []
    for key, b in spec["methods"].items():
        u = b.combine(m, tail)
        w = b.combine(
            n, tail
        )  # Orthogonal restoration of the mean does not use the tail.
        q = b.restore_mean(u)
        av.append(np.stack((q, b.restore_mean(w))).astype("f"))
        if "reduce" in spec and key != "tau":
            model = spec["reduce"]
            u = model.expand(model.take(u))
        y = d.decode(aligned_lift(b, u.astype(float)), 4)
        cy = covariance(b, b.encode(y))
        my = measure(y, s)
        values.append([compare(my, u, y, o) for u, o in [(ma, a), (mv, v)]])
        err = my["mean"] - m
        e = err.copy()
        e[ix] = 0
        top = b.order[:1024]
        rare = b.order[10240:]
        rare = rare[rare < len(m)]
        extra.append(
            [
                q[ix] - m[ix],
                err[ix],
                np.linalg.norm(e),
                np.linalg.norm(e[top]),
                np.linalg.norm(e[rare]),
                np.mean(e[rare]),
                np.max(abs(e)),
                np.sum((C - cy) ** 2),
            ]
        )
    return values, extra, np.stack(av), np.stack([m, n]).astype("f"), tail


def main():
    names = fit_inputs("validation")
    t = spec["tau"]
    b = t.model.codec
    methods = {"tau": b}
    for item in json.loads((out / "choice.json").read_text()).values():
        k = item["key"]
        methods[k] = SparseCodec.load(out / f"{k}.npz", b.ref)
    for exact in [0, 2048]:
        k = f"{exact}_32_0_posterior"
        methods[k] = SparseCodec.make(b, t.model.baseline, exact, 32, 0)
        methods[k].save(out / f"{k}.npz")
    spec["methods"] = methods
    (out / "stress.json").write_text(
        json.dumps({k: stress(v) for k, v in methods.items() if k != "tau"}, indent=2)
    )
    evaluate(names, methods, out)


def evaluate(names, methods, out):
    t = spec["tau"]
    b = t.model.codec
    tasks = [
        (i, n, seed, r) for seed in seeds for r in range(2) for i, n in enumerate(names)
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "10"))) as pool:
        rows = []
        for row in pool.imap(job, tasks):
            rows.append(row)
            if len(rows) % 25 == 0:
                print("scored", len(rows))
    y, d, U, B, tail = [
        np.array(x).reshape((6, len(names)) + np.shape(x[0]))
        for x in zip(*rows, strict=True)
    ]
    np.testing.assert_allclose(
        y[:, :, 0],
        np.load(out.parent / "exp_120/scores.npz")["values"][:, :, 1],
        atol=1e-7,
    )
    true = B.astype(float) - t.model.baseline
    mask = np.arange(len(b.avg))[None, :] != spec["target"][:, None]
    true *= mask[None, :, None]
    target = true[:, :, 1]

    def centered(a):
        return a - a.mean(1, keepdims=True)

    def cov(a):
        return np.sum(centered(a) * centered(target), axis=-1)

    base = cov(true[:, :, 0])
    results = {}
    L = []
    recalls = []
    directions = []
    all_codes = np.load(prep / "base.npz")["z"]
    for j, (key, model) in enumerate(methods.items()):
        w = U[:, :, j]
        x = (w[:, :, 0].astype(float) - t.model.baseline) * mask
        signal = cov(x)
        cos = (
            (x * target).sum(-1)
            / np.linalg.norm(target, axis=-1)
            / np.linalg.norm(x, axis=-1).clip(1e-9)
        )
        L.append(signal)
        directions.append(cos)
        hit = lambda a: np.stack(
            [cdist(z[:, 0], z[:, 1]).argmin(1) == np.arange(len(names)) for z in a]
        )
        mean_hit = hit(w)
        # Deliberately restrict this retrieval to the mean block.
        code = model.combine(
            B, np.zeros((*B.shape[:-1], model.width - model.depth_index))
        )
        z = geometry(model, code, all_codes)
        proj_hit = hit(z[..., : model.depth_index])
        recalls.append([proj_hit, mean_hit])
        a = y[:, :, j].mean((0, 1))
        e = d[:, :, j]
        r = dict(
            width=model.width
            + 256
            - (1225 - spec["reduce"].size if "reduce" in spec and key != "tau" else 0),
            input=a[0].tolist(),
            independent=a[1].tolist(),
            target=np.mean(e[:, :, :2] ** 2, axis=(0, 1)) ** 0.5,
            other=e[:, :, 2:].mean((0, 1)),
            raw_mean_recall=float(proj_hit.mean()),
            mean_recall=float(mean_hit.mean()),
            signal=float(signal.mean() / base.mean()),
            cosine=float(cos.mean()),
        )
        r.update(target=r["target"].tolist(), other=r["other"].tolist())
        results[key] = r
        print(
            key,
            r["width"],
            np.round(r["target"], 4),
            np.round(r["other"], 5),
            np.round([r["mean_recall"], r["signal"], r["cosine"]], 4),
            a[1, :3].round(5),
        )
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    np.savez(
        out / "scores.npz",
        names=names,
        arms=list(methods),
        metrics=metrics + ["detection_count_fraction_w2", "standardized_slices"],
        values=y,
        errors=d,
        cross=np.stack(L),
        reference=base,
        recall=np.stack(recalls),
        cosine=directions,
    )


if __name__ == "__main__":
    main()
