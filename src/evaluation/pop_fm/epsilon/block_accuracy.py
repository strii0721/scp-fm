"""Matched original draws, fixed outputs and independent replicate summaries."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS, line_average
from src.evaluation.pop_fm.epsilon.block_reconstruction import inspection
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng, save_rows
from src.evaluation.pop_fm.refine_scores import score_batch
from src.evaluation.pop_fm.reports.repeated_scores import (
    combine,
    marginal_and_sliced,
    transport_and_mmd,
)
from src.utils.io import atomic_json_save


def evaluate_accuracy(cfg, data, net, li, home, device, correct=None):
    info = []
    t, r, n = data.inputs.input_ids.shape
    spec = cfg["audit"]
    seeds = cfg["evaluation"]["seeds"]
    b = spec["replicates"]
    out = np.empty((t, r, len(seeds), b, len(METRICS)), dtype=np.float64)

    primary = np.empty((t, r, len(seeds), 1, len(METRICS)), dtype=np.float64)
    fixed = np.empty((t, r, 1, 1, len(METRICS)), dtype=np.float64)

    def collect(job, other, i, j, check):
        scores = combine(job.result(), other)
        if check is not None:
            np.testing.assert_allclose(
                scores[: len(check)], check, rtol=3.0e-6, atol=2.0e-6
            )
        fixed[i, j, 0, 0] = scores[0]
        primary[i, j, :, 0] = scores[1 : 1 + len(seeds)]
        out[i, j] = scores[1 + len(seeds) :].reshape(len(seeds), b, len(METRICS))

    with ThreadPoolExecutor(max_workers=spec["workers"]) as pool:
        pending = []
        for i, label in enumerate(data.labels):
            for j, ids in enumerate(data.inputs.input_ids[i]):
                x = data.x[ids]
                code = net.encode(torch.as_tensor(x, device=device))
                z = net.recover(code)
                support = net.support(z, n)
                if correct is not None:
                    support = correct(support)
                if not torch.isfinite(support).all() or (support < 0).any():
                    raise ValueError("Invalid output")
                y = support.cpu().numpy()
                d = inspection(net, z, torch.as_tensor(x, device=device))
                info.append(dict(target=label, round=j, rank=len(z.scores), **d))
                idx = samples(cfg, n, b, seeds, li, i, j)
                task = pool.submit(transport_and_mmd, x, y, idx, data.stats)
                other = marginal_and_sliced(
                    x, y, idx, data.stats, device, spec["batch"]
                )
                direct = None
                if j == 0:
                    # Compare two fresh draws of every condition to the original scorer.
                    direct = score_batch(
                        {"sample": y[idx[:2]]},
                        np.tile(x, (2, 1, 1)),
                        data.stats,
                        np.tile(data.eligible[i, j], (2, 1)),
                    )["sample"]
                pending.append((task, other, i, j, direct))
                if len(pending) >= 2 * spec["workers"]:
                    collect(*pending.pop(0))
            print(i + 1, t, label, flush=True)
        for args in pending:
            collect(*args)
    mean = line_average(out, data.eligible)
    dest = home / "replicates.npz"
    np.savez(
        dest,
        scores=out,
        targets=data.labels,
        seeds=seeds,
        metrics=METRICS,
        means=mean,
        primary=primary,
        fixed=fixed,
        initial_means=np.stack(
            [line_average(a, data.eligible)[0] for a in (primary, fixed)]
        ),
    )
    save_rows(home / "diagnostics.csv", info)
    return [dest, home / "diagnostics.csv"]


def samples(cfg, n, b, seeds, li, i, j):
    primary = np.array([rng(cfg, 51, s, li, i, j).integers(n, size=n) for s in seeds])
    repeat = [rng(cfg, 55, s, li, i, j).integers(n, size=(b, n)) for s in seeds]
    return np.concatenate([np.arange(n)[None], primary, *repeat])


def summarize(scores, reference, tau):
    if any(
        a.ndim != 2 or a.shape[1] != len(METRICS) or not np.isfinite(a).all()
        for a in (scores, reference)
    ):
        raise ValueError("Incomplete samples")
    return {
        "average": scores.mean(0),
        "tau": tau,
        "model": (scores <= tau).mean(0),
        "real": (reference <= tau).mean(0),
    }, {
        k: int(np.all(d <= tau, axis=1).sum())
        for k, d in [("model", scores), ("real", reference)]
    }


def report(cfg, names, home, tau):
    ref = np.loadtxt(
        Path(cfg["dataset"]["root"]) / "shared/references/replicates.csv",
        skiprows=1,
        delimiter=",",
    )
    report_with_reference(cfg, names, home, tau, ref)


def report_with_reference(cfg, names, home, tau, ref):
    """Use reference draws from the same input as the model under evaluation."""
    parts = []
    first = []
    for name, n in zip(names, cfg["dataset"]["conditions"], strict=True):
        with np.load(home / name / "replicates.npz", allow_pickle=False) as f:
            if f["scores"].shape != (
                n,
                cfg["evaluation"]["reconstruction_rounds"],
                len(cfg["evaluation"]["seeds"]),
                cfg["audit"]["replicates"],
                len(METRICS),
            ):
                raise ValueError("Replicate shape mismatch")
            np.testing.assert_array_equal(f["metrics"], METRICS)
            np.testing.assert_array_equal(f["seeds"], cfg["evaluation"]["seeds"])
            parts.append(f["means"])
            first.append(f["initial_means"])
    model = np.mean(parts, 0)
    if len(ref) != cfg["audit"]["reference_draws"]:
        raise ValueError("Unknown reference")
    np.testing.assert_allclose(
        np.sort(ref, axis=0)[
            int(np.ceil(cfg["evaluation"]["quantile"] * len(ref))) - 1
        ],
        tau,
    )
    stats, n = summarize(model, ref, tau)
    initial, fixed = np.mean(first, axis=0)
    table = {
        "iid": initial,
        "fixed": fixed,
        "tau": tau,
        "model": stats["model"],
        "real": stats["real"],
    }
    rows = [
        dict(arm=k, **dict(zip(METRICS, v.tolist(), strict=True)))
        for k, v in table.items()
    ]
    save_rows(home / "scores.csv", rows)
    np.savez(home / "replicates.npz", model=model, real=ref, metrics=METRICS)
    atomic_json_save({"scores": rows, "joint": n}, home / "results.json")
    print(n, rows, flush=True)
