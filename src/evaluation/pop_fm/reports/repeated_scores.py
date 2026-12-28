"""Evaluate draws from one decoded support against a separate measured group."""

import numpy as np
import torch

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_gpu import (
    _marginal_errors,
    _sliced_errors,
)
from src.evaluation.pop_fm.metrics.pop_mmd import _within, get_bandwidths
from src.evaluation.pop_fm.metrics.pop_w2 import (
    _centered_distance,
    _squared_distances,
    _w2,
)
from src.evaluation.pop_fm.pop_fm_eval import project
from src.evaluation.pop_fm.pop_reference import _correlation


def _kernel(d, sigmas):
    return sum(np.exp(-0.5 * d / s**2) for s in sigmas) / len(sigmas)


def transport_and_mmd(x, y, idx, stats):
    """Reuse costs and kernel matrices, preserving exact assignment and U statistics."""
    n = len(x)
    if (
        y.shape != x.shape
        or idx.ndim != 2
        or idx.shape[1] != n
        or idx.min() < 0
        or idx.max() >= n
    ):
        raise ValueError("Wrong positions")
    x = x.astype("f8")
    y = y.astype("f8")
    dx = _squared_distances(x, x)
    dy = _squared_distances(y, y)
    cross = _squared_distances(y, x)
    counts = np.zeros(idx.shape, dtype=np.float64)
    np.add.at(counts, (np.arange(len(idx))[:, None], idx), 1.0)
    w2 = np.array([_w2(cross[row]) for row in idx])
    shift2 = (
        dx.mean()
        + ((counts @ dy) * counts).sum(1) / n**2
        - 2 * (counts @ cross.mean(1)) / n
    )
    close = shift2 <= np.sqrt(np.finfo(float).eps) * cross.max()
    if close.any():
        shift2[close] = ((counts[close] @ y / n - x.mean(0)) ** 2).sum(1)
    centered = _centered_distance(w2, shift2, lambda r: (y[idx[r]], x))
    widths = get_bandwidths(stats)
    yy = ((counts @ _kernel(dy, widths)) * counts).sum(1)
    mmd = (
        (yy - n) / (n * (n - 1))
        + _within(_kernel(dx, widths))
        - 2 * (counts @ _kernel(cross, widths).sum(1)) / n**2
    )
    return {"w2": w2, "centered_w2": centered, "mmd2": mmd, "mean_l2": np.sqrt(shift2)}


@torch.inference_mode()
def marginal_and_sliced(x, y, idx, stats, device, batch):
    if x.shape != y.shape or idx.shape[1] != len(y) or batch <= 0:
        raise ValueError("Shape mismatch")
    raw = torch.as_tensor(x, device=device, dtype=torch.float64)
    cells = torch.as_tensor(y, device=device, dtype=torch.float64)
    slots = torch.as_tensor(idx, dtype=torch.long, device=device)
    center = cells - cells.mean(0)
    moments = torch.cat((center, center.square(), (cells == 0).double()), 1)
    variance = raw.var(dim=0, correction=1)
    zeros = (raw == 0).double().sum(0)
    projs = torch.as_tensor(project(y, stats), device=device)
    ordered = torch.as_tensor(project(x, stats), device=device).T.sort(dim=1).values
    selected = stats["selected"]
    active = selected[np.ptp(x[:, selected], axis=0) > 0]
    index = torch.as_tensor(active, device=device, dtype=torch.long)
    reference, _ = _correlation(raw.index_select(1, index)[None])
    specific = cells.index_select(1, index)
    i, j = torch.triu_indices(len(index), len(index), offset=1, device=device)
    pairs = reference[0, i, j]
    result = []
    for rows in slots.split(batch):
        var, zero = _marginal_errors(rows, moments, variance, zeros)
        sw, swc = _sliced_errors(rows, projs, ordered)
        corr, _ = _correlation(specific[rows])
        error = (corr[:, i, j] - pairs).square().mean(1).sqrt()
        result.append(torch.stack([var, zero, sw, swc, error]))
    vals = torch.cat(result, 1).cpu().numpy()
    return dict(
        zip(
            ["variance_mae", "zero_mae", "sw2", "centered_sw2", "corr_rmse"],
            vals,
            strict=True,
        )
    )


def combine(a, b):
    z = {**a, **b}
    return np.stack([z[m] for m in METRICS], axis=-1)
