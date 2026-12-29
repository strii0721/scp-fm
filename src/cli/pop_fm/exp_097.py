"""Compare gene-field reductions on H1 validation cells only."""

import json
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.h1 import g
from src.cli.pop_fm.score_096 import measure, metrics, out, score, seeds, setup, state
from src.nn.pop_fm.beta.full_panel import Decoder, pad
from src.nn.pop_fm.beta.imputation import Readout

dest = out.parent / "exp_097"
models = []
labels = [
    "mean_marginal",
    "mean_joint",
    "detection_marginal",
    "detection_joint",
    "full_marginal",
    "full_joint",
]


def run(arg):
    ci, t, seed, r = arg
    ids = state["targets"][t]
    n = min(128, len(ids) // 2)
    rng = np.random.default_rng([9630, ci, seed, r])
    ia, ib = rng.choice(ids, (2, n), replace=False)
    a, v = state["ref"][ia], state["ref"][ib]
    s = state["stats"]
    refs = [measure(x, s) for x in (a, v)]
    b = state["basis"]
    pair = np.stack([b.encode(pad(x)) for x in (a, v)])
    bank = state["c"][rng.choice(state["ntc"]["train"], n, replace=False)]
    decoder = Decoder(b, bank, seed)
    scores = []
    geo = []
    for model in models:
        entries = model.take(pair)
        geo.append(model.geometry(entries).astype("f"))
        z = model.expand(entries[0])
        y = decoder.marginal(z)
        h = decoder.shape(y, z, 2)
        assert np.array_equal(y.sum(1), h.sum(1)) and np.all(h >= 0)
        for value in [y, h]:
            view = measure(value, s)
            scores.append([score(view, u) for u in refs])
    return scores, geo


def main():
    setup()
    dest.mkdir(exist_ok=True)
    train = np.load(out / "train.npz")["z"].reshape(-1, 3 * g + 1226)
    for q in (1, 2, 3):
        model = Readout.fit(train, g, q)
        model.save(dest / f"readout_{q}.npz")
        models.append(model)
        print("readout", len(model.scale))
    names = sorted(state["targets"])
    jobs = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(14) as pool:
        results = []
        for v in pool.imap(run, jobs):
            results.append(v)
            if len(results) % 50 == 0:
                print("scored", len(results))
    val = np.stack([v[0] for v in results]).reshape(6, 50, len(labels), 2, -1)
    assert np.isfinite(val).all()
    prev = np.load(out / "scores.npz")
    np.testing.assert_allclose(val[:, :, 4:6], prev["scores"][:, :, :2], atol=1e-7)
    hits = []
    for q in range(3):
        z = np.stack([v[1][q] for v in results]).reshape(6, 50, 2, -1)
        hits.append(
            np.stack([cdist(x[:, 0], x[:, 1]).argmin(1) == np.arange(50) for x in z])
        )
    hits = np.stack(hits)
    np.savez(
        dest / "validation.npz",
        values=val,
        arms=labels,
        names=names,
        hits=hits,
        metrics=metrics,
    )
    v = val.mean((0, 1))
    recall = hits.mean((1, 2))
    ix = [0, 1, 2, 3, 4, 5, 8, 9]
    ratio = v[1::2, 1][:, ix] / v[5, 1, ix]
    good = (ratio.max(1) <= 1.1) & (recall >= prev["hits"][0].mean() - 0.03)
    best = int(np.flatnonzero(good)[0]) + 1 if good.any() else None
    d = dict(
        labels=labels,
        metrics=metrics,
        selection=best,
        scores=v.tolist(),
        recall=recall.tolist(),
        ratio=ratio.tolist(),
        indices=ix,
    )
    print("selection", best, recall.round(4), ratio.round(4))
    for k, m in zip(labels, v, strict=True):
        print(k, m[1].round(5))
    (dest / "selection.json").write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
