"""Prioritize fidelity across control abundance layers and non-target responses."""

import json
from itertools import product
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_121 import quality
from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.projection import inverse
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive, recover, response_axes
from src.nn.scp_fm.tau import Tau

out = prep.parent / "exp_123"
spec = {}
budgets = [4096, 4864, 5632, 6144]


def probe(op, seed=12300):
    rng = np.random.default_rng(seed)
    n = op.shape[1]
    rows = []
    for k in [1, 2, 4, 8]:
        indices = np.arange(512)[:, None]
        ix = rng.random((512, n)).argsort(1)[:, :k]
        for d in [6, 12, 24, 36]:
            x = rng.normal(size=(512, n))
            x[indices, ix] -= d
            z = x @ op.T
            row = [k, d]
            for y in [inverse(z, op), recover(z, op, np.full_like(x, d / 0.90))]:
                err = np.sqrt(np.mean((y[indices, ix] - x[indices, ix]) ** 2))
                hit = (y.argsort(1).argsort(1)[indices, ix] < k).mean()
                row += [float(err), float(hit)]
            rows.append(row)
    return rows


def job(arg):
    b = spec["old"]
    base = spec["base"]
    z = spec["means"]
    q = np.empty((2, z.shape[1], 8))
    for test, axes in spec["splits"]:
        if arg is not None:
            d, h, r1, r2 = arg
            m = Adaptive.make(b, base, axes[:, :d], h, r1, r2)
        else:
            m = b
        # Conserve memory. No covariance or depth fields are needed for these means.
        u = m.combine(z[:, test], np.zeros((2, len(test), m.width - m.depth_index)))
        q[:, test] = quality(z[:, test], m.restore_mean(u), spec["idx"][test], m, base)
    metrics = np.array(
        [
            np.sqrt(np.mean(q[..., 0] ** 2)),
            q[..., 1].mean(),
            q[0, :, 5].mean(),
            q[..., 2].mean(),
            q[..., 3].mean(),
        ]
    )
    width = m.n_mean + 900 if arg else m.width + 256
    return width, metrics, q


def main():
    out.mkdir(exist_ok=True, parents=True)
    p = Tau.load(prep.parent / "exp_116/model").model
    b = p.codec
    a = np.load(prep / "train.npz")
    t = a["z"][:, :2, : len(b.avg)].transpose(1, 0, 2).copy()
    query = a["idx"]
    folds = []
    for test in np.array_split(np.random.default_rng(12301).permutation(len(query)), 3):
        train = np.setdiff1d(np.arange(len(query)), test)
        axes = response_axes(b, p.baseline, t[0, train], query[train])
        folds.append((test, axes))
    spec.update(old=b, base=p.baseline, means=t, idx=query, splits=folds)
    args = [None] + list(
        product([0, 32, 96], [1024, 1536, 2048, 3072], [8, 12, 16], [12, 16, 20])
    )
    result = {}
    raw = {}
    with get_context("fork").Pool(6) as pool:
        for i, (arg, (width, met, q)) in enumerate(
            zip(args, pool.imap(job, args), strict=True)
        ):
            k = "tau" if arg is None else "_".join(map(str, arg))
            if i == 0:
                ref = np.maximum(met, [0.03, 1.0, 0.5, 0.08, 0.25])
                print(k, width, met)
            risk = float((met / ref).mean())
            result[k] = dict(
                arg=arg,
                width=width,
                risk=risk,
                metrics=met.tolist(),
                cosine=float(q[0, :, 6].mean()),
            )
            raw[k] = q
            if i % 12 == 0:
                print("cross-fit", i)
    axes = response_axes(b, p.baseline, t[0], query)
    choices = {}
    tests = {}
    for budget in budgets:
        cand = [k for k, v in result.items() if v["width"] <= budget]
        top = [k for k in cand if result[k]["metrics"][2] <= 1.2 * ref[2]]
        key = min(top or cand, key=lambda k: result[k]["risk"])
        d, h, r1, r2 = result[key]["arg"]
        model = Adaptive.make(b, p.baseline, axes[:, :d], h, r1, r2)
        assert model.width + 256 - 630 == result[key]["width"]
        model.save(out / f"{key}.npz")
        tests[r1] = probe(model.upper)
        tests[r2] = probe(model.lower)
        choices[budget] = dict(key=key, guard=bool(top), **result[key])
        print("selected", budget, choices[budget])
    (out / "screen.json").write_text(json.dumps(result, indent=2))
    (out / "choice.json").write_text(json.dumps(choices, indent=2))
    (out / "stress.json").write_text(json.dumps(tests, indent=2))
    np.savez(out / "trials.npz", names=a["names"], **raw)


if __name__ == "__main__":
    main()
