"""Evaluate sparse, asymmetric mean draws on fixed training endpoints."""

import json
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_208 import basis_groups, crps, energy
from src.cli.pop_fm.exp_215 import keys
from src.cli.scp_fm.exp_211 import load, panels, root
from src.cli.scp_fm.exp_211 import out as bank
from src.nn.pop_fm.beta.compact.conditional_draws import Completion
from src.nn.pop_fm.beta.compact.positive_draws import draw

out = bank.parent / "exp_224"
options = {
    "normal": ("normal", 4),
    "poisson": ("poisson", 4),
    **{
        f"{style}_{k}": (style, k if k > 0 else np.inf)
        for style in ("atom", "gamma", "two")
        for k in [1, 4, 16, 0]
    },
}
metrics = [
    "crps",
    "energy",
    "added",
    "source",
    "truth",
    "mean_shift",
    "rms_bias2",
    "zero_mean",
    "no_signal",
    "target_var",
    "violation",
]


def evaluate(x, Y, mu, op, groups):
    cr = crps(Y, x)
    violation = abs(op.observed(Y - mu)).max()
    v = Y.var(0, ddof=1)
    bias = (Y.mean(0) - mu) ** 2 - v / len(Y)
    return np.stack(
        [
            np.asarray(
                [
                    cr[g].mean(),
                    energy(Y[:, g], x[g]),
                    v[g].sum(),
                    0.0,
                    0.0,
                    (Y.mean(0)[g] - mu[g]).mean(),
                    bias[g].sum(),
                    np.mean(mu[g] == 0),
                    np.mean(op.prior.baseline[g] == 0),
                    np.sum(op.prior.sd[g] ** 2),
                    violation,
                ]
            )
            for g in groups
        ]
    )


def run(panel):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    f = np.load(bank / panel / "train.npz")
    ids = np.random.default_rng(20800).choice(
        np.flatnonzero(f["sizes"] >= 128), 24, replace=False
    )
    # Training batch 32 and subsequent draws are not used for the flow checkpoint check.
    a = f["target"][ids, 32:44]
    controls = np.load(root / panel / "training.npz")["controls"]
    results = []
    for k in keys:
        m = load(k, panel)
        b = m.field.codec.model.codec
        n = len(m.genes)
        pr = Completion.fit(m, {"controls": controls})
        axes = basis_groups(pr.prior.baseline)
        x = a[..., :n].astype(float)
        code = b.combine(x, a[..., n : n + 1226])
        value = b.restore_mean(code)
        signal = value.var(1, ddof=1)
        true = x.var(1, ddof=1)
        values = []
        for i, ix in enumerate(ids):
            y = value[i, 0]
            seeds = 22401 + int(ix) * 8 + np.arange(8)
            table = np.stack(
                [
                    evaluate(x[i, 0], draw(pr, y, seeds, *v), y, pr, axes)
                    for v in options.values()
                ]
            )
            for j, t in enumerate(axes):
                table[:, j, 3] = signal[i, t].sum()
                table[:, j, 4] = true[i, t].sum()
            values.append(table)
        vals = np.stack(values)
        print(
            panel,
            k,
            vals.mean(0)[:, 0, :3].round(7),
            vals[..., 10].max((0, 2)),
            flush=True,
        )
        results.append(vals)
    scores = np.stack(results, 1)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Invalid secondary sample")
    np.savez(
        d / "sparse.npz",
        values=scores,
        arms=list(options),
        keys=keys,
        names=f["names"][ids],
        metrics=metrics,
    )
    return scores.mean(0), scores[..., 10].max((0, 1, 3))


if __name__ == "__main__":
    with get_context("fork").Pool(3) as pool:
        table = pool.map(run, ["H1", *panels])
    score = np.stack([v[0] for v in table])[..., 0]
    ratio = score / score[:, :, :1].clip(1e-12)
    eligible = np.max([v[1] for v in table], axis=0) < 1e-5
    avg = ratio.mean((0, 1, 3))
    choose = int(np.argmin(np.where(eligible, avg, np.inf)))
    if not eligible[choose]:
        raise ArithmeticError("No compatible method")
    report = dict(
        arms=list(options),
        score=avg.tolist(),
        eligible=eligible.tolist(),
        chosen=list(options)[choose],
        details=ratio.tolist(),
    )
    (out / "decision.json").write_text(json.dumps(report, indent=2))
    print(report["chosen"], avg, eligible)
