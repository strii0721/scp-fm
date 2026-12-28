"""Compare native, encoded and rank-limited effects on genuinely held-out targets."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_196 import (
    Inputs,
    base,
    keys,
    load,
    outcomes,
    panels,
    partition,
    profiles,
    root,
    weights,
)
from src.cli.scp_fm.exp_196 import out as original
from src.cli.scp_fm.panel_eval import jobs, seeds, shuffled
from src.nn.scp_fm.composition import expressions
from src.nn.scp_fm.condition_weights import apply_weights, raw, unprojected
from src.nn.scp_fm.fit_local import average
from src.nn.scp_fm.phi import directions

out = root.parent / "exp_197"
arms = ["shared", "old", "new", "control", "shuffle", "old_full", "new_full"]
memo = {}


def contrasts(m, inp, idx, fs, delta):
    # A matched control descriptor uses the selected regularization and kernel.
    spec = {
        "shared": None,
        "old": fs["spec"]["old"],
        "new": fs["spec"][fs["alternative"]],
        "control": ["mask", "control", "poly", 10.0, 0.5],
    }
    v = weights(inp, idx, spec)
    r = apply_weights(m.field, v)
    c, d = m.prepare(m.genes[idx])
    np.testing.assert_allclose(c, r[1], atol=2e-6)
    u = apply_weights(m.field, v[1:3], delta)
    perm = shuffled(len(idx))
    return (
        np.concatenate([v, v[2:, :, :][:1, perm, :]]),
        np.stack([r[0], c, r[2], r[3], r[2, perm], *u]),
        d,
    )


def measure(estimate, target):
    # estimate: estimator x feature. target: whole, A1, B1, ... x feature, centered.
    dot = estimate @ target.T
    pred2 = np.square(estimate).sum(1)
    whole = np.square(target[0]).sum()
    shared = np.broadcast_to(whole, pred2.shape)
    repeat = np.full_like(pred2, np.nan)
    signal = repeat.copy()
    change = repeat.copy()
    if len(target) > 1:
        a, b = target[1::2], target[2::2]
        repeat[:] = (a * b).sum(1).mean()
        signal = dot[:, 1:].mean(1)
        change = pred2 - 2 * signal
    return np.stack(
        [
            shared,
            pred2,
            dot[:, 0],
            whole + pred2 - 2 * dot[:, 0],
            repeat,
            signal,
            change,
        ],
        -1,
    )


def observe(i):
    m = memo["model"]
    b = m.field.codec.model.codec
    key = memo["idx"][i]
    x = memo["x"][memo["edges"][i] : memo["edges"][i + 1]]
    groups = [x]
    if len(x) >= 256:
        for seed in seeds:
            ids = np.random.default_rng([12601, i, 128, seed, 0]).choice(
                len(x), (2, 128), replace=False
            )
            groups.extend(x[ids])

    def summarize(c):
        a, h = average(c, b.basis, m.stats)
        profile = m.chart.profile.encode(expressions(c, len(b.avg)))
        return a, h, profile

    inputs = [np.stack(block) for block in zip(*map(summarize, groups), strict=True)]
    native = outcomes(m, *inputs, np.array(list(map(len, groups))))
    scores = []
    for j, y in enumerate(native):
        train = memo["t"][j]
        effect = memo["w"][:, i] @ train
        delta = y - memo["common"][j]
        if j < 3:
            effect[:, key] = 0
            delta[:, key] = 0
        scores.append(measure(effect, delta))
    raw_state = raw(m, *inputs)
    u = (m.chart.transform(raw_state) - m.field.center) * m.field.scale
    direct = directions(m.field.codec, np.array([key]))[0] * m.field.scale
    # Only the diagnostic target uses the observed (not predicted) direct effect.
    u -= (native[0][:, key] - m.field.codec.model.baseline[key])[:, None] * direct
    u -= m.field.mean
    cfg = m.chart.primary
    metrics = []
    for subset in [np.arange(m.width), *cfg.sections]:
        metrics.append(measure(memo["effect"][:, i, subset], u[:, subset]))
    return i, (np.stack(scores, axis=1), np.stack(metrics, axis=1))


def run(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    fs = json.loads((original / "decision.json").read_text())
    assert fs["best"] == "split_coupled_poly_10.0_0.5"
    _, x, idx, sizes, genes = partition(panel, "validation", True)
    inp = Inputs.load(original / panel / "inputs.npz")
    m = load("base", base / panel)
    np.testing.assert_array_equal(genes, m.genes)
    np.testing.assert_array_equal(inp.idx, m.field.codec.model.train["idx"])
    t = dict(np.load(root / panel / "training.npz"))
    delta = unprojected(m, t, np.load(profiles / panel / "table_composition.npz"))
    w, effect, direct = contrasts(m, inp, idx, fs, delta)
    np.savez(
        d / "directions.npz",
        names=genes[idx],
        arms=arms,
        effect=effect,
        direct=direct,
        w=w,
    )
    del t
    h = np.load(original / panel / "outputs.npz")
    y = [h[k] for k in keys]
    center = [np.average(v, axis=0, weights=h["weights"]) for v in y]
    memo.update(
        model=m,
        x=x,
        idx=idx,
        edges=np.r_[0, np.cumsum(sizes)],
        w=w,
        effect=effect,
        t=y,
        common=center,
    )
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, observe, list(range(len(idx)))))
    memo.clear()
    native, latent = [
        np.stack(q) for q in zip(*[data[i] for i in range(len(idx))], strict=True)
    ]
    for v in (native, latent):
        assert np.isfinite(v[..., :4]).all() and np.isfinite(v[sizes >= 256]).all()
        assert np.isnan(v[sizes < 256, ..., 4:]).all()
    np.savez(
        d / "information.npz",
        arms=arms,
        keys=keys,
        latent=latent,
        native=native,
        names=genes[idx],
        sizes=sizes,
    )
    for v in (native, latent):
        r = v[..., 3].mean(0)
        print(panel, (r / r[:1]).round(5))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", 3)))
