"""Control the effect of higher-order constraints on the well-measured axes."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_177 import (
    Spectrum,
    base,
    jobs,
    load,
    measure,
    memo,
    pad,
    panels,
    partition,
    projected,
    root,
)
from src.cli.pop_fm.exp_177 import out as previous

out = root.parent / "exp_179"
settings = {
    "base": None,
    **{
        f"{key}_{k}_{s}": (key, k, s)
        for key in ["wide", "global", "short"]
        for k in [0, 3, 7, 12, 16]
        for s in [0.35, 0.65, 1.0]
    },
}


def test(i):
    ids = np.random.default_rng([17751, i]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    a, b = memo["x"][memo["edges"][i] + ids]
    raw = [memo["basis"].projected(pad(x)).astype(float) for x in (a, b)]
    real = list(map(measure, raw))
    v, d = projected(memo["m"], a, 17791 + i)
    ref = np.column_stack([d, v])
    z = {key: op.encode(raw[0]) for key, op in memo["bank"].items()}
    result = []
    for arg in settings.values():
        if arg is None:
            y = v
            trace = np.ones(1)
        else:
            key, k, s = arg
            y, trace = memo["bank"][key].solve(v, d, z[key], s, preserve=k)
            assert np.array_equal(y[:, :k], v[:, :k])
        diff = np.column_stack([d, y])
        error = np.max(abs(diff.T @ diff - ref.T @ ref)) / len(y)
        assert error < 1.0e-5 and abs(y.mean(0) - v.mean(0)).max() < 1.0e-5
        info = [
            error,
            np.sqrt(np.mean((v - y) ** 2)),
            trace.min() / max(trace[0], 1.0e-10),
        ]
        f = measure(y)
        result.append(
            [
                np.r_[
                    [np.sqrt(np.mean((g - h) ** 2)) for g, h in zip(f, r, strict=True)],
                    info,
                ]
                for r in real
            ]
        )
    return i, np.stack(result)


def run(panel, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    model = load("comp5158", base / panel)
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    basis = model.field.codec.model.codec.basis
    tr = np.load(root / panel / "training.npz")
    pts = basis.projected(pad(bg[tr["factor_rows"][:4096]])).astype(float)
    rng = np.random.default_rng(17703)
    directions = []
    for n in (48, 48, 7, 41):
        w = rng.normal(size=(n, 256))
        directions.append(w / np.linalg.norm(w, axis=0))
    bank = {
        k: Spectrum.load(previous / panel / f"{k}.npz")
        for k in ("wide", "global", "short")
    }
    memo.update(
        m=model,
        basis=basis,
        bank=bank,
        x=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        sd=pts.std(0).clip(1.0e-6),
        directions=directions,
    )
    valid = np.flatnonzero(sizes >= 256)
    tasks = np.sort(
        np.random.default_rng(17720).choice(valid, min(len(valid), 24), replace=False)
    )
    with get_context("fork").Pool(workers) as pool:
        group = dict(jobs(pool, test, tasks))
    memo.clear()
    v = np.stack([group[i] for i in tasks])
    ref = np.load(previous / panel / "train.npz")
    assert np.isfinite(v).all() and np.array_equal(genes[idx[tasks]], ref["names"])
    for key in ["base", *bank]:
        j = list(settings).index(key + "_0_1.0" if key != "base" else key)
        k = list(ref["arms"]).index(key + "_1.0" if key != "base" else key)
        np.testing.assert_allclose(
            v[:, j], ref["values"][:, k], rtol=1.0e-9, atol=1.0e-10
        )
    np.savez(d / "train.npz", values=v, names=genes[idx[tasks]], arms=list(settings))
    print(panel, "old checked", v.mean(0)[:16, 0, :4].round(5))
    return v.mean(0)


def choose(x):
    ratios = x / x[:, :1].clip(1.0e-12)
    ok = (ratios[:, :, :, [0, 2, 3]] <= 1.01).all(axis=(0, 2, 3))
    loss = ratios[:, :, 0, [0, 1, 3, 4, 5]].mean((0, 2))
    legal = ok & np.array([k == "base" or k.startswith("wide_") for k in settings])
    j = np.argmin(np.where(legal, loss, np.inf))
    return dict(
        arms=list(settings),
        allowed=ok.tolist(),
        loss=loss.tolist(),
        choice=list(settings)[j],
    )


if __name__ == "__main__":
    x = np.stack([run(p, int(os.getenv("WORKERS", 7))) for p in ["H1", *panels]])
    decision = choose(x)
    (out / "decision.json").write_text(json.dumps(decision, indent=2))
    print(
        decision["choice"],
        min(
            v for v, ok in zip(decision["loss"], decision["allowed"], strict=True) if ok
        ),
    )
