"""Cross-fitted shrinkage and a zero-observation reference for count margins."""

import json
import time

import numpy as np

from src.cli.pop_fm.exp_181 import (
    Margins,
    load,
    marginal_errors,
    panels,
    parent,
    root,
)
from src.cli.pop_fm.exp_181 import out as prev
from src.nn.pop_fm.beta.compact.moments import enforce
from src.nn.pop_fm.beta.compact.reliability import Reliability

out = root.parent / "exp_182"
widths = (512, 1024, 1536, 2560, 5120)
mixes = (
    [("fixed", s) for s in (0.25, 0.5, 0.75, 1.0)]
    + [("adaptive", s) for s in (0.0, 0.25, 0.5)]
    + [("shared", 0.0)]
)
fields = ("joint", "second", "raw")
settings = {
    "base": None,
    **{
        f"{key}_{k}_{s}_{n}": (key, k, s, n)
        for key in fields
        for k, s in mixes
        for n in widths
    },
}


def trial(panel):
    start = time.perf_counter()
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    m = load("comp5158", parent / panel)
    b = m.field.codec.model.codec
    idx = m.field.codec.model.train["idx"]
    g = len(b.avg)
    low = b.avg <= np.quantile(b.avg, 0.25)
    high = b.avg >= np.quantile(b.avg, 0.75)
    tr = np.load(root / panel / "training.npz")["full"]
    a, c = tr[:, 3:5].swapaxes(0, 1).astype(float)
    u = b.lift(b.take(a)).astype(float)
    err = np.stack([marginal_errors(t, u, g) for t in (a, c)], 1)

    def reduce(q):
        return np.concatenate(
            [
                q.mean(2),
                q[np.arange(len(idx)), :, idx],
                q[:, :, low].mean(2),
                q[:, :, high].mean(2),
            ],
            -1,
        )

    base = reduce(abs(err))
    table = [base]
    extra = [(0, 0, 0)]
    ops = {
        key: Margins.load(prev / panel / f"{key}.npz").prefix(max(widths))
        for key in fields
    }
    training = {k: [] for k in ops}
    for j in [0, 5, 6, 7, 8]:
        h = tr[:, j]
        pred = b.lift(b.take(h))
        for key, op in ops.items():
            training[key].append(op.take(h).astype(float) - op.take(pred))
    folds = np.array_split(np.random.default_rng(18200).permutation(len(idx)), 5)
    for key, op in ops.items():
        z0 = op.take(u).astype(float)
        x = op.take(a) - z0
        history = np.stack(training[key], 1)
        Reliability.fit(history).save(d / f"{key}.npz")
        rel = []
        for hold in folds:
            train = np.setdiff1d(np.arange(len(idx)), hold)
            assert not np.intersect1d(train, hold).size
            rel.append(Reliability.fit(history[train]))
        j = op.indices
        for style, s in mixes:
            w = np.empty_like(x)
            for h, r in zip(folds, rel, strict=True):
                w[h] = r.blend(x[h], style, s)
            p = u[:, j + g] + w * op.gain[:, 0]
            q = u[:, j + 2 * g] + w * op.gain[:, 1]
            z, v = enforce(u[:, j], p, q)
            delta = np.stack([z - u[:, j + g], v - u[:, j + 2 * g]], -1)
            errdelta = abs(err[:, :, j] - delta[:, None]) - abs(err[:, :, j])
            for n in widths:
                ix = j[:n]
                diff = np.zeros_like(err)
                diff[:, :, ix] = errdelta[:, :, :n]
                row = base + reduce(diff)
                if style == "fixed" and s == 0.5 and n == 1024:
                    t = op.prefix(n).apply(u, op.take(a)[:, :n], strength=s)
                    ref = np.stack([marginal_errors(k, t, g) for k in (a, c)], 1)
                    np.testing.assert_allclose(row, reduce(abs(ref)), atol=1.0e-10)
                table.append(row)
                extra.append(
                    [
                        np.mean([r.ratio[:n].mean() for r in rel]),
                        np.sqrt((x[:, :n] ** 2).mean()),
                        np.sqrt((w[:, :n] ** 2).mean()),
                    ]
                )
        print(panel, key, round(time.perf_counter() - start, 2))
    t = np.stack(table, axis=1)
    assert np.isfinite(t).all()
    np.savez(
        d / "train.npz", values=t, arms=list(settings), names=m.genes[idx], detail=extra
    )
    return t.mean(0)


def decide(x):
    r = x / x[:, :1].clip(1.0e-10)
    ok = (r[:, :, 1, :2] <= 1.03).all((0, 2)) & (r[:, :, 0, 2:4].mean(0) <= 1.05).all(1)
    cost = np.asarray(
        [0 if v is None or v[1] == "shared" else v[-1] for v in settings.values()]
    )
    loss = r[:, :, 0, :2].mean((0, 2)) + 0.005 * cost / 512
    chosen = {}
    for n in [1024, 2560, 5120]:
        mask = ok & (cost <= n)
        chosen[str(n)] = list(settings)[np.argmin(np.where(mask, loss, np.inf))]
    return dict(
        arms=list(settings),
        allowed=ok.tolist(),
        loss=loss.tolist(),
        chosen=chosen,
        config=settings,
    )


if __name__ == "__main__":
    assert set(json.loads((prev / "decision.json").read_text())["chosen"].values()) == {
        "base"
    }
    result = decide(np.stack([trial(panel) for panel in ["H1", *panels]]))
    (out / "decision.json").write_text(json.dumps(result, indent=2))
    print(result["chosen"])
