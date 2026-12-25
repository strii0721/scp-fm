"""Independent Monte Carlo repetitions of a fixed, measured-input task."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.evaluation.pop_bootstrap import METRICS, line_average
from src.evaluation.pop_diagnosis import rng, save_rows
from src.evaluation.refine_scores import score_batch
from src.evaluation.repeated_scores import (
    combine,
    marginal_and_sliced,
    transport_and_mmd,
)
from src.nn.restore_blocks import frozen_model
from src.utils.io import atomic_json_save


def evaluate(cfg, data, models, li, home, device):
    net = frozen_model(cfg, data, device)
    t, r, n = data.inputs.input_ids.shape
    spec = cfg["audit"]
    seeds = cfg["evaluation"]["seeds"]
    b = spec["replicates"]
    out = np.empty((t, r, len(seeds), b, len(METRICS)), dtype=np.float64)

    def collect(job, other, i, j, check):
        scores = combine(job.result(), other)
        if check is not None:
            np.testing.assert_allclose(
                scores[: len(check)], check, rtol=3.0e-6, atol=2.0e-6
            )
        out[i, j] = scores.reshape(len(seeds), b, len(METRICS))

    with ThreadPoolExecutor(max_workers=spec["workers"]) as pool:
        pending = []
        for i, label in enumerate(data.labels):
            for j, ids in enumerate(data.inputs.input_ids[i]):
                x = data.x[ids]
                code = net.encode(torch.as_tensor(x, device=device))
                y = net.support(net.recover(code), n).cpu().numpy()
                idx = np.concatenate(
                    [rng(cfg, 55, s, li, i, j).integers(n, size=(b, n)) for s in seeds]
                )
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
        dest, scores=out, targets=data.labels, seeds=seeds, metrics=METRICS, means=mean
    )
    return [dest]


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
    parts = []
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
    model = np.mean(parts, 0)
    ref = np.loadtxt(
        Path(cfg["dataset"]["root"]) / "shared/references/replicates.csv",
        skiprows=1,
        delimiter=",",
    )
    if len(ref) != cfg["audit"]["reference_draws"]:
        raise ValueError("Unknown reference")
    np.testing.assert_allclose(
        np.sort(ref, axis=0)[
            int(np.ceil(cfg["evaluation"]["quantile"] * len(ref))) - 1
        ],
        tau,
    )
    stats, n = summarize(model, ref, tau)
    rows = [
        dict(arm=k, **dict(zip(METRICS, v.tolist(), strict=True)))
        for k, v in stats.items()
    ]
    save_rows(home / "scores.csv", rows)
    np.savez(home / "replicates.npz", model=model, real=ref, metrics=METRICS)
    atomic_json_save({"scores": rows, "joint": n}, home / "results.json")
    print(n, rows, flush=True)
