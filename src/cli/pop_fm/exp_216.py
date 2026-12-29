"""Check target-blind sparse response readout on known, predicted and stress endpoints."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_215 import codec, keys, measure, metrics
from src.cli.pop_fm.exp_215 import out as prev
from src.cli.scp_fm.exp_211 import load, panels, root
from src.cli.scp_fm.exp_211 import out as bank
from src.nn.pop_fm.beta.compact.transfer import breakdown
from src.nn.scp_fm.bootstrap_bank import coordinates

out = prev.parent / "exp_216"


def forecast(m, raw, names):
    b = m.field.codec.model.codec
    z = coordinates(m, raw)
    ctx = m.prepare(names)
    y = np.stack(
        [
            np.stack([m.transport(u, (ctx[0][i], ctx[1][i])) for u in a])
            for i, a in enumerate(z)
        ]
    )
    w = np.zeros((*z.shape[:2], b.width), np.float32)
    w[..., : b.depth_index] = m.from_coordinates(y)[..., : b.depth_index]
    np.testing.assert_allclose(
        b.restore_mean(w[0, 0]), m.targets(y[0, 0])[0][: len(m.genes)], atol=2e-5
    )
    return w


def summary(b, x, z, idx):
    result = []
    for t in range(0, len(x), 6):
        r = slice(t, t + 6)
        a = measure(b, x[r], z[r], idx[r]).mean(1)
        u = breakdown(x[r], b.restore_mean(z[r]), b.avg)
        t = u.sum(1)
        direct = u[np.arange(len(u)), idx[r]]
        result.append(np.column_stack((a, t[:, 2:7], direct[:, 2:7])))
    return np.vstack(result)


def stress(b, training, arms, codec=codec, reencode=False):
    # The same test coordinates for all inverses within each fixed width.
    n = len(b.avg)
    rows = 24
    settings = []
    origin = training[:rows]
    rng = np.random.default_rng(21601)
    block = b.order[b.exact : b.limit].reshape(-1, 64)
    use = b.avg[block] > 0.05
    good = np.flatnonzero(use.sum(1) >= 8)
    if len(good) < 8:
        raise ValueError("Insufficient eligible blocks")
    for clustered in (True, False):
        for j in (1, 2, 4, 8):
            take = []
            for _ in range(rows):
                if clustered:
                    i = rng.choice(good)
                    g = rng.choice(block[i, use[i]], j, replace=False)
                else:
                    q = rng.choice(good, j, replace=False)
                    g = np.array([rng.choice(block[i, use[i]]) for i in q])
                take.append(g)
            take = np.array(take)
            for sign in (-1, 1):
                y = origin.copy()
                y[np.arange(rows)[:, None], take] *= 1 + sign * 0.90
                settings.append((clustered, j, sign, take, y))
    target = np.stack([v[-1] for v in settings])
    z = b.take(target)
    original = b.take(origin)
    output = []
    for v in arms:
        cur = codec(b, v)
        y = cur.restore_mean(cur.take(target) if reencode else z)
        null = cur.restore_mean(cur.take(origin) if reencode else original)
        ans = []
        for i, (joint, count, sign, take, truth) in enumerate(settings):
            active = (np.arange(rows)[:, None], take)
            e = (y[i] - truth[:, :n]) ** 2
            move = (y[i] - null) ** 2
            delta = (truth[:, :n] - origin[:, :n]) ** 2
            sq = e[active].mean(1)
            change = delta[active].mean(1)
            move[active] = 0
            ans.append(np.stack([sq, move.sum(1), change], axis=1))
        output.append(ans)
    return (
        np.asarray(output),
        np.asarray([(int(j), k, s) for j, k, s, *_ in settings]),
        np.array([len(good), len(block), use.sum()]),
    )


def run(panel):
    dest = out / panel
    dest.mkdir(exist_ok=True, parents=True)
    select = json.loads((prev / "decision.json").read_text())
    arms = list(
        dict.fromkeys(
            [
                "pair",
                "linear",
                select["chosen"],
                select["minimum"],
                "adaptive",
                "adaptive_pair",
                "global",
            ]
        )
    )
    data = np.load(bank / panel / "validation.npz")
    old = np.load(prev.parent / "exp_214" / panel / "error.npz")
    tr = np.load(root / panel / "training.npz")["controls"]
    src, truth, idx, names = data["source"], data["target"], data["idx"], data["names"]
    results, simulation, coverage = [], [], []
    for k in keys:
        m = load(k, panel)
        b = m.field.codec.model.codec
        n = len(m.genes)
        x = truth[..., :n]
        z = b.combine(x, truth[..., n : n + 1226])
        pred = forecast(m, src, names)
        rows = []
        for v in arms:
            cur = codec(b, v)
            rows.append(np.stack([summary(cur, x, u, idx) for u in (z, pred)], axis=1))
        a = np.stack(rows, 1)
        j = list(old["keys"]).index(k)
        for ix, col in ((0, 0), (2, 1), (1, 2)):
            np.testing.assert_allclose(
                a[:, 0, 0, ix], old["values"][:, j, 0, col, 1], atol=1e-5
            )
        np.testing.assert_allclose(
            a[:, 0, 0, 10:15], old["values"][:, j, 0, 0, 2:7], atol=1e-5
        )
        results.append(a)
        s, t, c = stress(b, tr, arms)
        simulation.append(s)
        coverage.append(c)
        print(panel, k, arms, a.mean(0)[:, :, [0, 3]].round(4), flush=True)
    values = np.stack(results, 1)
    assert np.isfinite(values).all() and np.isfinite(simulation).all()
    labels = ["bias", "var_error", "real", "out", "cross"]
    np.savez(
        dest / "inverse.npz",
        values=values,
        arms=arms,
        names=names,
        idx=idx,
        keys=keys,
        roles=["known", "forecast"],
        metrics=[*metrics, *labels, *["direct_" + s for s in labels]],
        stress=simulation,
        design=t,
        coverage=coverage,
    )


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        pool.map(run, ["H1", *panels])
