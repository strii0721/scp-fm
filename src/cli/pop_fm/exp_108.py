"""Nonuniform projection and matched distances on held-out H1 validation populations."""

import json
import sys
from multiprocessing import get_context

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_107 import geometry, sample, spec
from src.cli.pop_fm.score_096 import (
    g,
    measure,
    metrics,
    out,
    score,
    seeds,
    setup,
    state,
)
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec

dest = out.parent / "exp_108"
linear = "linear" in sys.argv[1:]
if linear:
    dest = dest / "linear"
models = {}


def data(arg):
    a, v, _, _ = sample(arg)
    full = np.stack([state["basis"].encode(pad(z)) for z in (a, v)])
    return np.hstack([full[:, :g], full[:, 3 * g :]])


def test(model, raw, controls, ix):
    x = model.combine(raw[..., :g], raw[..., g:])
    z = geometry(model, x, controls)

    def hits(y):
        return np.stack(
            [cdist(w[:, 0], w[:, 1]).argmin(1) == np.arange(len(w)) for w in y]
        )

    recall = [hits(z)]
    draws = []
    choice = []
    scale = model.ref.marginal
    for correct in [False, True]:
        m = model.restore_mean(x, correct, clip=correct)
        y = scale.geometry(np.concatenate([m, raw[..., g:]], -1))
        recall.append(hits(y))
        # Compare independent same-condition and control candidates, one per trial.
        q = model.take(controls[:300])
        h = scale.geometry(
            np.hstack(
                (
                    model.restore_mean(q, correct, clip=correct),
                    q[:, model.depth_index :],
                )
            )
        ).reshape(6, 50, -1)
        choice.append(
            ((y[:, :, 0] - y[:, :, 1]) ** 2).sum(-1) < ((y[:, :, 0] - h) ** 2).sum(-1)
        )
        d = m[:, :, 0] - raw[:, :, 0, :g]
        draws.append(
            [
                float(np.sqrt((d[:, np.arange(50), ix] ** 2).mean())),
                float(np.linalg.norm(d, axis=-1).mean()),
            ]
        )
    return np.array(recall), np.array(choice), draws


def job(arg):
    a, v, bank, j = sample(arg)
    s = state["stats"]
    seed = arg[2]
    ma, mv = [measure(x, s) for x in (a, v)]
    decoder = next(iter(models.values())).ref.decoder(bank, seed)
    scores = []
    diagnostic = []
    for name in spec["selected"]:
        b = models[name]
        z = b.encode(a)
        y = decoder.decode(b.lift(z), 2)
        p = measure(y, s)
        scores.append([score(p, w) for w in (ma, mv)])
        e = p["mean"] - ma["mean"]
        high = b.order[: b.exact]
        diagnostic.append(
            [
                e[j],
                np.linalg.norm(e[high]),
                np.max(abs(e)),
                np.linalg.norm(e),
                np.linalg.norm(ma["mean"] - mv["mean"]),
            ]
        )
    return scores, diagnostic


def main():
    setup()
    dest.mkdir(exist_ok=True)
    names = sorted(state["targets"])
    v = np.load(out / "validation.npz")
    assert list(v["names"]) == names
    ix = spec["target"] = v["idx"]
    tasks = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(10) as pool:
        raw = np.stack(pool.map(data, tasks)).reshape(6, 50, 2, -1)
    noise = float(
        np.sqrt(
            np.mean(
                (
                    raw[:, :, 0, :g][:, np.arange(50), ix]
                    - raw[:, :, 1, :g][:, np.arange(50), ix]
                )
                ** 2
            )
        )
    )
    ref = PopulationCodec.load(out.parent / "exp_100/codec.npz")
    f = np.load(out / "base.npz")
    c = f["z"]
    threshold = np.load(out / "scores.npz")["hits"][0].mean() - 0.03
    hits = []
    vs = []
    screening = {}
    chosen = []
    for exact in [0, 1024, 2048, 3072]:
        good = []
        for rank in [40, 48] if not exact else [16, 24, 32, 40, 48, 64]:
            name = f"h{exact}_r{rank}"
            b = BlockCodec.fit(
                ref, f["base"], c, rank, exact=exact, orthogonal=bool(exact)
            )
            models[name] = b
            rec, ctrl, diagnostic = test(b, raw, c, ix)
            hits.append(rec)
            vs.append(ctrl)
            rate = rec.mean((1, 2))
            passed = (
                (not linear or rate[1] + 1e-10 >= threshold)
                and rate[-1] >= threshold
                and diagnostic[-1][0] <= 1.2 * noise
            )
            if passed:
                good.append(name)
            screening[name] = dict(
                width=b.width,
                recall=rate.tolist(),
                vs_control=ctrl.mean((1, 2)).tolist(),
                error=diagnostic,
                passed=bool(passed),
            )
            print(name, b.width, rate.round(4), np.round(diagnostic[-1], 5))
        if exact:
            chosen.append(good[0] if good else name)
    smallest = min(chosen, key=lambda n: models[n].width)
    b = models[smallest]
    preferred = [
        n for n, m in models.items() if m.exact == b.exact and m.width < b.width
    ]
    chosen += (["h3072_r48"] if linear else preferred[-1:]) + ["h0_r48"]
    spec["selected"] = chosen
    print("chosen", chosen)
    np.savez(dest / "screen.npz", names=names, labels=list(models), hits=hits, vs=vs)
    (dest / "screen.json").write_text(json.dumps(screening, indent=2))
    for name in chosen:
        models[name].save(dest / f"{name}.npz")
    with get_context("fork").Pool(14) as pool:
        result = []
        for i, row in enumerate(pool.imap(job, tasks)):
            result.append(row)
            if i % 50 == 49:
                print("checked", i + 1)
    y, d = [
        np.array(x).reshape((6, 50) + np.shape(x[0])) for x in zip(*result, strict=True)
    ]
    assert np.isfinite(y).all() and np.isfinite(d).all()
    base = np.load(out.parent / "exp_099/scores.npz")["values"][:, :, -1, 1].mean(
        (0, 1)
    )
    prev = np.load(out.parent / "exp_107/scores.npz")["values"][:, :, 3]
    np.testing.assert_allclose(y[:, :, -1], prev, atol=1e-6)
    np.savez(
        dest / "scores.npz",
        values=y,
        diagnostics=d,
        metrics=metrics,
        arms=chosen,
        names=names,
    )
    report = {}
    for i, name in enumerate(chosen):
        a = y[:, :, i].mean((0, 1))
        err = float(np.sqrt(np.mean(d[:, :, i, 0] ** 2)))
        ratio = (a[1] / base)[[0, 1, 2, 3, 4, 5, 8, 9, 10]]
        record = screening[name]
        passed = bool(
            (not linear or record["recall"][1] + 1e-10 >= threshold)
            and record["recall"][2] >= threshold
            and err <= 1.2 * noise
            and ratio.max() <= 1.1
            and a[0, 2] <= d[:, :, i, -1].mean()
        )
        report[name] = dict(
            **record,
            input=a[0].tolist(),
            independent=a[1].tolist(),
            ratio=ratio.tolist(),
            target=err,
            noise=noise,
            accepted=passed,
        )
        print(name, passed, round(err, 5), round(ratio.max(), 5), a[1, :5].round(6))
    (dest / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
