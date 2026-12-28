"""Recompute empirical limits for explicitly selected measured populations."""

import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import (
    METRICS,
    line_average,
    reference_limits,
    score_line,
)
from src.evaluation.pop_fm.epsilon.block_accuracy import (
    evaluate_accuracy,
    report_with_reference,
)
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng, save_rows
from src.nn.pop_fm.epsilon.restore_blocks import frozen_model


def new_reference(cfg, ids, line):
    c, r, n = ids.shape
    seeds = cfg["evaluation"]["seeds"]
    b = cfg["audit"]["reference_draws"]
    if n > 256:
        raise ValueError("Too many cells for byte positions")
    idx = np.empty((c, r, len(seeds), b, n), dtype="u1")
    for k, s in enumerate(seeds):
        idx[:, :, k] = rng(cfg, cfg["audit"]["stream"], s, line).integers(
            n, size=(c, r, b, n), dtype="u1"
        )
    return SimpleNamespace(input_ids=ids.copy(), positions=idx)


def fresh_stream(cfg):
    ev = cfg["evaluation"]
    seed = int(rng(cfg, cfg["audit"]["stream"]).integers(2**32))
    if seed == ev["seed"]:
        raise ValueError("Overlapping model draws")
    return {**cfg, "evaluation": {**ev, "seed": seed}}


def score_selected(cfg, data, li, home, device, y, *, prior=None):
    net = frozen_model(cfg, data, device)
    spec = cfg["audit"]
    settings = fresh_stream(cfg)
    print(
        "Evaluation populations",
        data.name,
        y.input_ids.shape,
        settings["evaluation"]["seed"],
        flush=True,
    )
    path = home / "reference.npz"
    token = hashlib.sha256(y.positions).hexdigest()
    with ProcessPoolExecutor(
        max_workers=spec["workers"],
        mp_context=multiprocessing.get_context("forkserver"),
    ) as pool:
        ref, valid = score_line(
            data.x,
            y,
            data.stats,
            pool,
            workers=spec["workers"],
            device=device,
            batch_size=spec["bootstrap_batch"],
        )
    np.savez(
        path,
        scores=ref,
        valid=valid,
        means=line_average(ref, valid),
        ids=y.input_ids,
        **({} if prior is None else {"original_ids": prior}),
        targets=data.labels,
        positions=token,
        model_seed=settings["evaluation"]["seed"],
        seeds=cfg["evaluation"]["seeds"],
        metrics=METRICS,
    )
    other = SimpleNamespace(**{**vars(data), "inputs": y, "eligible": valid})
    return [path, *evaluate_accuracy(settings, other, net, li, home, device)]


def report(cfg, names, home, tau):
    # The archive validates the split, but its thresholds belong to the first inputs.
    means = []
    for name, c in zip(names, cfg["dataset"]["conditions"], strict=True):
        with (
            np.load(home / name / "reference.npz", allow_pickle=False) as f,
            np.load(home / name / "replicates.npz", allow_pickle=False) as draws,
        ):
            np.testing.assert_array_equal(f["targets"], draws["targets"])
            np.testing.assert_array_equal(f["seeds"], cfg["evaluation"]["seeds"])
            np.testing.assert_array_equal(f["metrics"], METRICS)
            if f["ids"].shape != (
                c,
                cfg["evaluation"]["reconstruction_rounds"],
                cfg["dataset"]["cells"],
            ):
                raise ValueError("Invalid scoring inputs")
            value = line_average(f["scores"], f["valid"])
            np.testing.assert_allclose(f["means"], value, atol=1.0e-12)
            means.append(value)
    actual, bounds = reference_limits(means, cfg["evaluation"]["quantile"])
    save_rows(home / "tau.csv", [dict(zip(METRICS, bounds.tolist(), strict=True))])
    report_with_reference(cfg, names, home, bounds, actual)
