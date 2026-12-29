"""Calibrate hurdle generator on controls then measure target-free group reconstruction."""

import json
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.exp_110 import detect
from src.cli.pop_fm.score_096 import measure, metrics, out, score, seeds, setup, state
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.copula.hurdle import Hurdle

dest = out.parent / "exp_111"
candidates = [(m, a) for m in ["normal", "mixture"] for a in [0.75, 1.0, 1.25]]


def evaluate(a, v, bank, seed, settings, j=0):
    s = state["stats"]
    b = spec["model"]
    ma, mv = measure(a, s), measure(v, s)
    full = b.lift(b.encode(a))
    values = []
    err = []
    for mode, k in settings:
        d = (
            spec["hurdle"].decoder(b.basis, len(a), seed, mode, k)
            if mode != "bank"
            else b.ref.decoder(bank, seed)
        )
        y = d.decode(full, 2)
        my = measure(y, s)
        values.append(
            [
                np.r_[score(my, o), np.mean((detect(y) - detect(x)) ** 2) ** 0.5]
                for o, x in [(ma, a), (mv, v)]
            ]
        )
        err.append([my["mean"][j] - ma["mean"][j], ma["mean"][j] - mv["mean"][j]])
    return np.array(values), np.array(err)


def screen(i):
    rng = np.random.default_rng([11101, i])
    a, v, bank = state["c"][rng.choice(spec["pool"], (3, 128), replace=False)]
    return evaluate(a, v, bank, 17 + i, [("bank", 0)] + candidates)[0]


def job(arg):
    a, v, bank, j = sample(arg)
    return evaluate(a, v, bank, arg[2], spec["selected"], j)


def main():
    dest.mkdir(exist_ok=True)
    setup()
    names = sorted(state["targets"])
    v = np.load(out / "validation.npz")
    assert list(v["names"]) == names
    spec["target"] = v["idx"]
    ref = PopulationCodec.load(out.parent / "exp_100/codec.npz")
    b = BlockCodec.load(out.parent / "exp_108/h3072_r16.npz", ref)
    spec["model"] = b
    selection = np.random.default_rng(11000).choice(
        state["ntc"]["train"], 8192, replace=False
    )
    model = Hurdle.fit(state["c"][selection], b.basis)
    model.save(dest / "hurdle.npz")
    spec["hurdle"] = Hurdle.load(dest / "hurdle.npz")
    spec["pool"] = np.setdiff1d(state["ntc"]["train"], selection)
    print("fitted", (dest / "hurdle.npz").stat().st_size)
    with get_context("fork").Pool(12) as pool:
        raw = np.stack(pool.map(screen, range(32)))
    avg = raw.mean(0)[:, 1]
    ratio = (avg[1:] / avg[:1])[:, [0, 1, 8, 9, 5, 12]]
    loss = np.mean(np.log(ratio) ** 2, axis=-1)
    chosen = [int(np.argmin(loss[:3])), int(3 + np.argmin(loss[3:]))]
    spec["selected"] = [candidates[i] for i in chosen]
    np.savez(dest / "screen.npz", values=raw, ratio=ratio, loss=loss, chosen=chosen)
    (dest / "choice.json").write_text(json.dumps(spec["selected"]))
    print("selection", spec["selected"], ratio.round(4))
    jobs = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(12) as pool:
        rows = []
        for i, row in enumerate(pool.imap(job, jobs)):
            rows.append(row)
            if i % 50 == 49:
                print("predicted", i + 1)
    y, d = [
        np.array(x).reshape((6, 50) + np.shape(x[0])) for x in zip(*rows, strict=True)
    ]
    prev = np.load(out.parent / "exp_110/scores.npz")
    assert list(prev["names"]) == names
    y = np.concatenate([prev["values"][:, :, [0, 3]], y], axis=2)
    d = np.concatenate([prev["diagnostics"][:, :, [0, 3]], d], axis=2)
    arms = ["bank", "factor", "normal", "mixture"]
    assert np.isfinite(y).all()
    np.savez(
        dest / "scores.npz",
        names=names,
        values=y,
        diagnostics=d,
        arms=arms,
        metrics=metrics + ["detection_count_fraction_w2"],
    )
    report = {}
    avg = y.mean((0, 1))
    for i, arm in enumerate(arms):
        ratio = (avg[i, 1] / avg[0, 1])[[0, 1, 5, 2, 3, 4, 8, 9, 10, 11, 12]]
        err = np.sqrt(np.mean(d[:, :, i] ** 2, axis=(0, 1)))
        ok = (
            ratio[:3].max() <= 1.05
            and ratio[3:].max() <= 1.1
            and err[0] <= 1.2 * err[1]
        )
        report[arm] = dict(
            input=avg[i, 0].tolist(),
            independent=avg[i, 1].tolist(),
            target=err.tolist(),
            ratio=ratio.tolist(),
            passed=bool(ok),
        )
        print(arm, bool(ok), ratio.round(5), err.round(5))
    (dest / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
