"""Exact, equal-weight empirical W2. No regularization or iterative OT tolerance."""

import multiprocessing
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.evaluation.replay_inputs import Inputs, atomic_npz, output, run_name, unit


def assignment_cost(cost):
    """Return optimal per-cell squared cost and chosen columns for a square matrix.

    Row and column offsets do not affect an assignment. Reducing the cost matrix
    before solving improves speed when gene-vector norms vary substantially.
    """
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1] or not cost.size:
        raise ValueError("Equal nonempty populations required")
    reduced = cost - cost.min(axis=1, keepdims=True)
    reduced -= reduced.min(axis=0, keepdims=True)
    rows, cols = linear_sum_assignment(reduced)
    return cost[rows, cols].mean(), cols


def reference_w2(values, fixed, indices):
    """Compute all draws from one condition's Gram matrix, gathering pool rows."""
    x = np.asarray(values, dtype=np.float64)
    gram = x @ x.T
    norms = gram.diagonal().copy()
    gram *= -2.0
    gram += norms[:, None]
    gram += norms[None, :]
    np.maximum(gram, 0, out=gram)
    result = np.empty((*indices.shape[:2], 2), dtype=np.float64)
    for side in range(2):
        for r, ids in enumerate(fixed[side]):
            cost = np.ascontiguousarray(gram[ids].T)
            for k, draw in enumerate(indices[r]):
                result[r, k, side] = assignment_cost(cost[draw])[0]
    return np.sqrt(result)


# Fork only on the CPU node, before any device initialization. Read-only input
# maps and cell ID arrays are inherited rather than copied into every worker.
_shared = None


def _one(job):
    data = _shared
    folder = unit(output(data.cfg) / "runs", job)
    target = folder / "ot.npz"
    if not target.exists():
        cells, axes, fixed, indices, _ = data.get(job)
        pcs = (cells - axes["mean"]) @ axes["components"].T
        scores = np.stack(
            [reference_w2(x, fixed, indices) for x in (pcs, cells)], axis=2
        )
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite reference at {folder}")
        atomic_npz(target, real=scores)
    return run_name(job), job["sample_key"]


def compute(cfg, jobs, workers):
    global _shared
    _shared = Inputs(cfg)
    started = time.monotonic()
    with multiprocessing.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for i, (run, key) in enumerate(pool.imap_unordered(_one, jobs, chunksize=1), 1):
            print(
                f"Exact W2 {i}/{len(jobs)} {run}/{key} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )
