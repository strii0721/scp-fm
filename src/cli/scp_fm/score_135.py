"""Audit held-out direction, amplitude and independent signal after freezing choices."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.h1 import groups as target_indices
from src.cli.pop_fm.h1 import load
from src.cli.pop_fm.score_096 import seeds
from src.cli.scp_fm.exp_135 import LocalFlow, input_bank, original, out, prior
from src.nn.sc_fm.contexts import blocks, combine, estimator, grid, groups

memo = {}


def estimate(m, idx):
    a = np.load(out / "cv.npz")
    settings = json.loads((out / "frozen.json").read_text())
    bank = input_bank(m)
    u = estimator(bank, np.arange(len(bank["idx"])), idx, a["weights"])
    ids = dict(
        none=0,
        full_profile=original,
        unified=settings["unified"],
        specific=settings["specific"],
    )
    for k in ["cross", "h1", "shape", "abundance", "ensemble", "joint"]:
        ids[k] = grid.index((k, "linear", 3.0, 0.5))
    arr = {
        k: combine(u, a["endpoint"], blocks(m), i) - m.field.mean
        for k, i in ids.items()
    }
    names = list(m.genes[idx])
    c, d = m.prepare(names)
    np.testing.assert_allclose(arr["none"], 0, atol=1e-6)
    np.testing.assert_allclose(
        (arr["full_profile"] @ m.field.basis) @ m.field.basis.T, c, atol=1e-6
    )
    return dict(original=c, **arr), d


def collect(item):
    i, k, seed, r = item
    ids = memo["targets"][k]
    n = min(128, len(ids) // 2)
    batches = np.random.default_rng([12601, i, n, seed, r]).choice(
        ids, (2, n), replace=False
    )
    return (
        i,
        2 * seeds.index(seed) + r,
        np.stack(
            [memo["m"].coordinates(memo["m"].encode(memo["ref"][j])) for j in batches]
        ),
    )


def compare(y, x, parts):
    # Remove only a single common response before calculating conditional contrast.
    summary = []
    errors = []
    for ix in parts:
        a = y[:, :, :, ix].astype(float)
        b = x[:, ix].astype(float)
        diff = ((a - b[None, :, None, :]) ** 2).sum(-1).mean((0, 2))
        a -= a.mean(1, keepdims=True)
        b -= b.mean(0)
        signal = (a[:, :, 0] * a[:, :, 1]).sum(-1).mean()
        mag = (b * b).sum(-1).mean()
        dot = (a * b[None, :, None, :]).sum(-1).mean()
        summary.append(
            [
                signal,
                mag,
                dot,
                dot / max(signal, 1e-12),
                dot / max(np.sqrt(max(mag * signal, 0)), 1e-9),
            ]
        )
        errors.append(diff)
    return np.stack(summary), np.stack(errors, axis=-1)


def run(workers):
    m = LocalFlow.load(prior / "residual")
    targets = target_indices("validation")
    names = list(targets)
    ix = {g: i for i, g in enumerate(m.genes)}
    idx = np.array([ix[g] for g in names])
    pred, direct = estimate(m, idx)
    assert not set(idx) & set(m.field.codec.model.train["idx"])
    print(
        "reference coverage",
        [(v[idx, -1].sum(), len(idx)) for v in input_bank(m)["other"]],
    )
    memo.update(m=m, ref=load("validation"), targets=targets)
    tasks = [(i, k, s, r) for i, k in enumerate(names) for s in seeds for r in range(2)]
    v = np.empty((6, len(names), 2, m.width), "f")
    with get_context("fork").Pool(workers) as pool:
        for i, r, w in pool.imap_unordered(collect, tasks):
            v[r, i] = w
    table = {}
    values = []
    for arm, delta in pred.items():
        y = m.field.mean + direct + delta
        row, e = compare(v, y, blocks(m))
        values.append(e)
        table[arm] = row.tolist()
    raw = np.stack(values)
    ratio = raw.mean(1) / raw[list(pred).index("none")].mean(0)
    for k, x in zip(pred, ratio, strict=True):
        print(k, "MSE", x.round(5), "contribution", np.array(table[k])[:, 3].round(4))
    np.savez(
        out / "validation.npz",
        targets=names,
        idx=idx,
        truth=v,
        predicted=np.stack(list(pred.values())),
        direct=direct,
        arms=list(pred),
        errors=raw,
        ratio=ratio,
        groups=groups,
    )
    (out / "summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    run(int(os.getenv("WORKERS", "6")))
