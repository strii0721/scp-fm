"""Reference distributions for reconstruction from a fixed empirical input X."""

from __future__ import annotations

from collections import deque
from math import ceil

import numpy as np

from src.evaluation.pop_fm.bootstrap.pop_bootstrap_cpu import bootstrap_cpu
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_gpu import bootstrap_gpu
from src.evaluation.pop_fm.pop_fm_eval import METRIC_FIELDS

METRICS = tuple(METRIC_FIELDS)


def score_line(expression, inputs, stats, pool, *, workers, device, batch_size):
    """Compute nine errors on exactly the same draws. Preserve seed and replicate axes."""
    c, r, s, b, n = inputs.positions.shape
    result = np.empty((c, r, s, b, len(METRICS)), dtype=np.float64)
    valid = np.empty((c, r, len(stats["selected"])), dtype=bool)
    pending = deque()
    widths = {"mmd_bandwidths": stats["mmd_bandwidths"]}

    def collect():
        ci, ri, x, positions, job = pending.popleft()
        scores = bootstrap_gpu(
            x, positions, stats, device=device, batch_size=batch_size
        )
        scores.update(job.result())
        for i, m in enumerate(METRICS):
            values = scores[m].reshape(s, b)
            if m == "corr_rmse" and valid[ci, ri].sum() < 2:
                if not np.isnan(values).all():
                    raise ValueError(
                        "Unexpected correlation for an input without gene pairs"
                    )
            elif not np.isfinite(values).all():
                raise FloatingPointError(f"Invalid {m} in condition {ci}, round {ri}")
            result[ci, ri, :, :, i] = values
        if (ci * r + ri + 1) % 50 == 0:
            print(f"Scored {ci * r + ri + 1}/{c * r} inputs", flush=True)

    for ci, ri in np.ndindex(c, r):
        x = expression[inputs.input_ids[ci, ri]]
        valid[ci, ri] = np.ptp(x[:, stats["selected"]], axis=0) > 0
        positions = inputs.positions[ci, ri].reshape(s * b, n)
        job = pool.submit(bootstrap_cpu, x, np.asarray(positions), widths)
        pending.append((ci, ri, x, positions, job))
        if len(pending) >= 2 * workers:
            collect()
    while pending:
        collect()
    return result, valid


def line_average(scores, valid):
    """Average rounds, seeds, then conditions. Drop only rounds without valid pairs."""
    if (
        scores.ndim != 5
        or scores.shape[-1] != len(METRICS)
        or valid.shape[:2] != scores.shape[:2]
    ):
        raise ValueError("Expected condition, round, seed, replicate and metric axes")
    keep = valid.sum(axis=-1) >= 2
    if not keep.any(axis=1).all():
        raise ValueError("A condition has no valid correlation rounds")
    for i, name in enumerate(METRICS):
        values = scores[..., i]
        finite = np.isfinite(values)
        if name == "corr_rmse":
            if not (finite == keep[..., None, None]).all() or np.isinf(values).any():
                raise ValueError("Unexpected missing correlations")
        elif not finite.all():
            raise ValueError(f"Invalid {name}")
    return np.nanmean(scores, axis=1).mean(axis=1).mean(axis=0)


def reference_limits(line_means, quantile):
    """Give each cell line equal weight. Use the empirical quantile without interpolation."""
    if not 0 < quantile <= 1:
        raise ValueError("Invalid quantile")
    aggregate = np.mean(np.stack(line_means), axis=0)
    if aggregate.ndim != 2 or not np.isfinite(aggregate).all() or not len(aggregate):
        raise ValueError("Invalid bootstrap summaries")
    rank = ceil(quantile * len(aggregate))
    return aggregate, np.sort(aggregate, axis=0)[rank - 1]
