"""Test the empirical bootstrap criterion separately from independent population recovery."""

import json
import os
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.score_096 import out as prep
from src.cli.pop_fm.score_096 import seeds, setup, state
from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS, reference_limits
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_cpu import bootstrap_cpu
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_gpu import bootstrap_gpu
from src.evaluation.pop_fm.metrics.pop_mmd import fit_bandwidths
from src.evaluation.pop_fm.refine_scores import score_batch
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.log_chart import aligned_lift
from src.nn.scp_fm.tau import Tau
from src.nn.scp_fm.upsilon import Upsilon

out = prep.parent / "exp_125"
arms = [
    "empirical",
    "independent",
    "tau",
    "tau_resample",
    "compact",
    "compact_resample",
    "overlap",
    "all_moments",
]


def normalized(c):
    assert np.issubdtype(c.dtype, np.integer) and c.min() >= 0 and c.sum(1).min() > 0
    return expression(pad(c))


def one(arg):
    i, t, seed, r = arg
    x, other, _, _ = sample(arg)
    n = len(x)
    a = normalized(x)
    stats = state["stats"]
    eligible = np.ptp(a[:, stats["selected"]], axis=0) > 0
    draws = np.random.default_rng([12501, i, seed, r]).integers(0, n, size=(1000, n))
    ref = bootstrap_cpu(a, draws, stats)
    ref.update(bootstrap_gpu(a, draws, stats, device="cpu", batch_size=24))
    ref = np.column_stack([ref[m] for m in METRICS])
    assert np.isfinite(ref).all()
    # Test all nine reference computations against direct scoring.
    if i == 0:
        direct = score_batch(
            {"check": a[draws[:2]]},
            np.stack((a, a)),
            stats,
            np.stack((eligible, eligible)),
        )["check"]
        np.testing.assert_allclose(direct, ref[:2], rtol=1e-6, atol=2e-7)
    idx = np.random.default_rng([12502, i, seed, r]).integers(0, n, size=n)
    tau = spec["tau"]
    u = spec["compact"]
    b = tau.model.codec
    z = tau.encode(x)
    h = z[b.width :]
    dec = tau.hist.decoder(tau.readout, b.basis, h, n, seed)
    base = normalized(dec.decode(aligned_lift(b, z[: b.width].astype(float)), 4))
    encoded = u.encode(x)
    compact = normalized(u.decode(encoded, seed, 4, n=n))
    overlap = normalized(u.decode(encoded, seed, 8, strata="overlap", n=n))
    oracle = normalized(dec.decode(b.basis.encode(pad(x)).astype(float), 4))
    vals = [
        a[idx],
        normalized(other),
        base,
        base[idx],
        compact,
        compact[idx],
        overlap,
        oracle,
    ]
    scores = score_batch(
        {k: v[None] for k, v in zip(arms, vals, strict=True)},
        a[None],
        stats,
        eligible[None],
    )
    return ref, np.stack([scores[k][0] for k in arms]), n


def run(role, dest):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    setup(role)
    names = sorted(state["targets"])
    tau = Tau.load(prep.parent / "exp_116/model")
    u = Upsilon.load(prep.parent / "exp_124/5860")
    spec.update(tau=tau, compact=u, target=np.zeros(len(names), dtype=int))
    rows = np.load(prep / "axes.npz")["encoder_rows"]
    a = np.concatenate([normalized(state["c"][ix]) for ix in np.array_split(rows, 32)])
    widths = fit_bandwidths(
        a, [np.arange(len(rows))], seed=12500, scales=[0.5, 1.0, 2.0]
    )
    state["stats"]["mmd_bandwidths"] = widths
    del a
    print("computed train-only bandwidths", widths)
    tasks = [
        (i, t, seed, r) for seed in seeds for r in range(2) for i, t in enumerate(names)
    ]
    with get_context("fork").Pool(int(os.getenv("WORKERS", "6"))) as pool:
        res = []
        for row in pool.imap(one, tasks):
            res.append(row)
            if len(res) % 12 == 0:
                print("scored", len(res), len(tasks))
    ref, v, n = [
        np.array(x).reshape((6, len(names)) + np.shape(x[0]))
        for x in zip(*res, strict=True)
    ]
    samples, limit = reference_limits([ref.mean((0, 1))], 0.95)
    score = v.mean((0, 1))
    assert np.isfinite(score).all()
    np.savez(
        dest / "strict.npz",
        arms=arms,
        metrics=METRICS,
        names=names,
        reference=ref,
        values=v,
        n=n,
        threshold=limit,
        widths=widths,
    )
    result = dict(
        metrics=list(METRICS), limit=limit.tolist(), mean=samples.mean(0).tolist()
    )
    print("limit", limit)
    for k, y in zip(arms, score, strict=True):
        result[k] = dict(
            scores=y.tolist(),
            passed=(y <= limit).tolist(),
            total=int(np.sum(y <= limit)),
        )
        print(k, result[k]["total"], y.round(7))
    (dest / "strict.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run("validation", out)
