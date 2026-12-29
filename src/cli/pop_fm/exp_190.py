"""Measure the value of each low-rank marginal channel outside its fitting conditions."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_181 import load, panels, parent, root
from src.nn.pop_fm.beta.compact.curve import Curve
from src.nn.pop_fm.beta.compact.moments import marginal_errors
from src.nn.pop_fm.beta.compact.subspace import Subspace, features

out = root.parent / "exp_190"
memo = {}
widths = [1, 4, 16, 32, 64]
modes = ["regress", "project", "raw", "half", "adapt"]
arms = {"base": (None, None, 0, 0)}
for both, prefix in [(False, "second"), (True, "both")]:
    arms[prefix + "_center"] = (both, "center", 0, 0)
    for k in widths:
        for kind in modes:
            arms[f"{prefix}_{kind}_{k}"] = (
                both,
                kind,
                k,
                0 if kind == "regress" else k,
            )


def summarize(y, x, idx):
    err = abs(marginal_errors(x, y, y.shape[-1] // 3))
    tgt = err[np.arange(len(idx)), idx]
    return np.hstack([err.mean(1), tgt, (err.sum(1) - tgt) / (err.shape[1] - 1)])


def prepare(i):
    x = memo["data"][:, i]
    b = memo["b"]
    z = b.take(x)
    a = memo["curve"].apply(b.lift(z), "moving", "large")
    return i, (a[:, : 3 * len(b.avg)].copy(), features(z, b, memo["cross"]))


def fold(ids):
    idx = memo["idx"]
    train = np.setdiff1d(np.arange(len(idx)), ids)
    a = memo["a"]
    g = len(memo["curve"].mean)
    data = memo["data"][..., : 3 * g]
    f = memo["f"]
    curve = memo["curve"]
    base = a[ids, 1]
    feat = f[ids, 1]
    x = data[ids, 1].astype(float)
    ref = data[ids, 2].astype(float)
    protect = curve.weight(base, "large")
    fitdata = [
        np.take(t[train], [0, 3, 4, 5, 6], axis=1).astype(float) for t in [data, a, f]
    ]
    old = None
    scores = []
    shrink = []
    for both, kind, k, _ in arms.values():
        if both is None:
            y = base
        else:
            if old != both:
                op = Subspace.fit(*fitdata, idx[train], curve, max(widths), both)
                shrink.append(op.gain)
                r = op.take(x) - op.take(base)
                old = both
            z = op if not k else op.shorten(k)
            y = z.restore(base, r[..., : z.width], feat, kind, protect)
        np.testing.assert_array_equal(y[:, :g], base[:, :g])
        scores.append(np.stack([summarize(y, t, idx[ids]) for t in [x, ref]], axis=1))
    return ids, np.stack(scores, axis=1), np.array(shrink)


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    m = load("comp5158", parent / panel)
    b = m.field.codec.model.codec
    idx = m.field.codec.model.train["idx"]
    curve = Curve.load(root.parent / "exp_183" / panel / "curve.npz")
    data = np.load(root / panel / "training.npz")["full"][
        :, [0, 1, 2, 5, 6, 7, 8]
    ].copy()
    memo.update(b=b, cross=m.chart.cross, idx=idx, curve=curve, data=data)
    with get_context("fork").Pool(workers) as pool:
        prepared = dict(pool.map(prepare, range(7)))
    memo["a"], memo["f"] = [
        np.stack(group, axis=1)
        for group in zip(*[prepared[i] for i in range(7)], strict=True)
    ]
    del prepared
    print(panel, len(idx), "lifted")
    folds = np.array_split(np.random.default_rng(19001).permutation(len(idx)), 5)
    v = np.full((len(idx), len(arms), 2, 6), np.nan)
    gains = []
    with get_context("fork").Pool(min(5, workers)) as pool:
        for ids, value, gain in pool.map(fold, folds):
            v[ids] = value
            gains.append(gain)
    memo.clear()
    assert np.isfinite(v).all()
    np.savez(
        d / "train.npz",
        arms=list(arms),
        names=m.genes[idx],
        values=v,
        gains=gains,
        fold=np.argsort(np.hstack(folds)),
    )
    print(panel, v.mean(0)[[0, 1, 27, 52], :, :2].round(6))
    return v.mean(0)


def choose(v):
    r = v / v[:, :1].clip(1.0e-12)
    ok = (r[..., :2] <= 1.01).all((0, 2, 3)) & (r[..., 2:4].mean((0, 2)) <= 1.05).all(1)
    widths = np.array([a[-1] for a in arms.values()])
    loss = r[..., :2].mean((0, 2, 3)) + 0.001 * widths / 32.0

    def best(mask):
        if not mask.any():
            return None
        return list(arms)[np.argmin(np.where(mask, loss, np.inf))]

    return dict(
        arms=list(arms),
        spec=arms,
        loss=loss.tolist(),
        allowed=ok.tolist(),
        chosen=best(ok),
        measured=best(ok & (widths > 0)),
    )


if __name__ == "__main__":
    v = np.stack(
        [run(panel, int(os.getenv("WORKERS", 4))) for panel in ["H1", *panels]]
    )
    result = choose(v)
    (out / "decision.json").write_text(json.dumps(result, indent=2))
    print(result["chosen"], result["measured"])
