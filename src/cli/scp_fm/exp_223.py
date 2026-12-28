"""Do proposed off-target mean shifts survive the population encoder and inverse?"""

import json
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_216 import bank, forecast, keys, load
from src.cli.scp_fm.exp_222 import assess, fit, names, panels, root, sources
from src.cli.scp_fm.exp_222 import out as prev
from src.cli.scp_fm.panel_eval import shuffled

out = root / "exp_223"
arms = ["shared", "old", "half", "pair", "mix", "native_mix", "shuffle"]


def location(b, y):
    q = y @ b.basis.axes
    return np.column_stack([b.project(y - q @ b.basis.axes.T), q])


def summarize(b, raw, tx, full, common, idx):
    rows = []
    for i in range(0, len(raw), 6):
        s = slice(i, i + 6)
        y = b.restore_mean(raw[s])
        avg = y.mean(1)
        error = y - tx[s]
        t = (np.arange(len(y)), idx[s])
        diff = avg - full[s]
        direct = abs(diff[t])
        diff[t] = 0
        a = avg - common
        d = full[s] - common
        a[t] = 0
        d[t] = 0
        cos = (
            (a * d).sum(1)
            / np.linalg.norm(a, axis=1).clip(1e-10)
            / np.linalg.norm(d, axis=1).clip(1e-10)
        )
        vv = y.var(axis=1, ddof=1).sum(1)
        rows.append(
            np.column_stack(
                (
                    (error**2).sum(-1).mean(1),
                    (diff**2).sum(1),
                    (diff**2).sum(1) - vv / y.shape[1] + direct**2,
                    cos,
                    direct,
                    vv,
                )
            )
        )
    return np.vstack(rows)


def score(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    ix, means, w, x = sources(panel, True)
    a, q = np.split(np.arange(len(ix)), [len(means)])
    common, pred, rows = fit(a, q, ix, w, means, x)
    idx = ix[q]
    choice = json.loads((prev / "decision.json").read_text())["chosen"]
    assert choice == "all_0.3_mix"
    pair = pred[names.index("all_0.3_alone")]
    chosen = pred[names.index(choice)]
    np.testing.assert_allclose(chosen, 0.5 * (pair + pred[1]), atol=1e-6)
    perm = shuffled(len(idx))
    direct = np.stack(
        [pred[0], pred[1], 0.5 * pred[1], pair, chosen, chosen, chosen[perm]]
    )
    direct[:, np.arange(len(q)), idx] = 0
    del pred, x
    real = np.load(root / "exp_202" / panel / "evaluation.npz")
    truth = real["truth"]
    f = np.load(bank / panel / "validation.npz")
    src, tx = f["source"], f["target"][..., : len(common)]
    np.testing.assert_array_equal(real["idx"], idx)
    np.testing.assert_array_equal(f["idx"], idx)
    native = assess(truth - common, direct, idx, rows)
    old = np.load(root / "exp_216" / panel / "inverse.npz")
    results = []
    for j, k in enumerate(keys):
        m = load(k, panel)
        b = m.field.codec.model.codec
        original = forecast(m, src, f["names"])
        h, _ = m.prepare(f["names"])
        last = b.depth_index
        position = h[:, :last] / m.field.scale[:last]
        extra = location(b, pair)
        moves = [
            np.zeros_like(position),
            position,
            0.5 * position,
            extra,
            0.5 * (position + extra),
            location(b, chosen),
            location(b, direct[-1]),
        ]
        values = []
        for name, move in zip(arms, moves, strict=True):
            raw = original.copy()
            raw[..., :last] += (move - position)[:, None]
            y = summarize(b, raw, tx, truth, common, idx)
            if name == "old":
                np.testing.assert_allclose(
                    y[:, 0], old["values"][:, j, 0, 1, 0], atol=2e-5
                )
            values.append(y)
        results.append(np.stack(values, 1))
        print(panel, k, np.mean(values, 1)[:, [0, 2, 3, 4]].round(6), flush=True)
    np.savez(
        d / "outcome.npz",
        native=native.transpose(1, 0, 2),
        arms=arms,
        keys=keys,
        idx=idx,
        names=f["names"],
        values=np.stack(results, 1),
        metrics=["sse", "mean_off", "bias", "specific", "direct", "variance"],
        common=common,
        pair=pair,
        chosen=chosen,
    )


if __name__ == "__main__":
    with get_context("fork").Pool(3) as pool:
        pool.map(score, panels)
