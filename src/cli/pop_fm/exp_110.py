"""Does the decoder need individual cells at inference?"""

import json
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.score_096 import measure, metrics, out, score, seeds, setup, state
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.copula import Copula

dest = out.parent / "exp_110"
arms = ["bank", "independent", "depth", "factor", "factor_no_shape"]


def detect(a):
    return np.sort((a > 0).mean(1))


def job(arg):
    i, t, seed, r = arg
    a, v, bank, j = sample(arg)
    s = state["stats"]
    target = [measure(x, s) for x in (a, v)]
    ground = [detect(x) for x in (a, v)]
    b = spec["model"]
    code = b.encode(a)
    full = b.lift(code)
    vals = []
    timings = []
    diagnostics = []
    errors = []
    for mode in arms[:-1]:
        tic = time.perf_counter()
        decoder = (
            b.ref.decoder(bank, seed)
            if mode == "bank"
            else spec["noise"].decoder(b.basis, len(a), seed, mode)
        )
        pre = decoder.marginal(full)
        y = decoder.shape(pre, full, 2)
        timings.append(time.perf_counter() - tic)
        for x in [y, pre] if mode == "factor" else [y]:
            p = measure(x, s)
            vals.append(
                [
                    np.r_[score(p, q), np.mean((detect(x) - d) ** 2) ** 0.5]
                    for q, d in zip(target, ground, strict=True)
                ]
            )
            diagnostics.append(
                [
                    p["mean"][j] - target[0]["mean"][j],
                    target[0]["mean"][j] - target[1]["mean"][j],
                ]
            )
            errors.append(np.mean(np.all(x == a, axis=1)))
    return vals, timings, diagnostics, errors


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
    model = Copula.fit(state["c"][selection], b.basis)
    model.save(dest / "copula.npz")
    spec["noise"] = Copula.load(dest / "copula.npz")
    print("trained", (dest / "copula.npz").stat().st_size)
    jobs = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(12) as pool:
        results = []
        for i, row in enumerate(pool.imap(job, jobs)):
            results.append(row)
            if i % 50 == 49:
                print("decoded", i + 1)
    y, t, d, e = [
        np.array(x).reshape((6, 50) + np.shape(x[0]))
        for x in zip(*results, strict=True)
    ]
    assert np.isfinite(y).all()
    baseline = np.load(out.parent / "exp_108/scores.npz")
    k = list(baseline["arms"]).index("h3072_r16")
    np.testing.assert_allclose(
        y[:, :, 0, :, :-1], baseline["values"][:, :, k], atol=1e-6
    )
    np.savez(
        dest / "scores.npz",
        values=y,
        names=names,
        metrics=metrics + ["detection_count_fraction_w2"],
        times=t,
        diagnostics=d,
        arms=arms,
        aligned_exact=e,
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
    print("median", np.median(t, axis=(0, 1)))


if __name__ == "__main__":
    main()
