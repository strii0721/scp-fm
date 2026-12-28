"""Batched bootstrap errors for one fixed reconstruction input X."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation.pop_fm.pop_fm_eval import GENE_METRICS, SLICED_METRICS, project
from src.evaluation.pop_fm.pop_reference import _correlation


def _marginal_errors(rows, moments, variance, zeros):
    """Use draw multiplicities to compute sample variance and zero fractions."""
    n = rows.size(1)
    counts = moments.new_zeros(rows.shape)
    counts.scatter_add_(1, rows, torch.ones_like(counts))
    sums, squares, zero_counts = (counts @ moments).chunk(3, dim=1)
    draw_var = (squares - sums.square() / n).clamp_min_(0) / (n - 1)
    return (draw_var - variance).abs().mean(1), (zero_counts - zeros).abs().mean(1) / n


def _sliced_errors(rows, projections, ordered):
    """Sort separately along each projection, keeping repeated cells."""
    samples = projections[rows].transpose(1, 2).contiguous()
    delta = samples.sort(dim=2).values - ordered
    centered = delta - delta.mean(dim=2, keepdim=True)
    return delta.square().mean((1, 2)).sqrt(), centered.square().mean((1, 2)).sqrt()


@torch.inference_mode()
def bootstrap_gpu(x, positions, stats, *, device, batch_size) -> dict[str, np.ndarray]:
    """Return five errors e(X*, X) per draw, in the supplied order.

    Each row of positions indexes the cells in x with replacement. Work in
    float64 after the same PCA projection used for model scoring. Only the
    selected genes and projected values are expanded across sampled cells.
    """
    x, positions = np.asarray(x), np.asarray(positions)
    if x.ndim != 2 or len(x) < 2 or not x.size or not np.isfinite(x).all():
        raise ValueError(
            "Expected a finite cell-by-gene matrix with at least two cells"
        )
    if (
        positions.ndim != 2
        or not positions.size
        or positions.shape[1] != len(x)
        or positions.dtype.kind not in "iu"
        or positions.min() < 0
        or positions.max() >= len(x)
    ):
        raise ValueError("Expected in-range cell positions [replicates, cells]")
    if batch_size < 1:
        raise ValueError("Expected a positive batch size")

    ids = torch.as_tensor(positions.astype(np.int64), device=device)
    cells = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=device)
    centered = cells - cells.mean(0)
    # A common translation reduces cancellation for nearly constant genes.
    moments = torch.cat((centered, centered.square(), (cells == 0).double()), dim=1)
    _, squares, zeros = moments.sum(dim=0).chunk(3)
    variance = squares / (len(x) - 1)

    projected = torch.as_tensor(project(x, stats), dtype=torch.float64, device=device)
    ordered = projected.T.contiguous().sort(dim=1).values

    # The reference alone determines which pairs enter every correlation score.
    selected = np.asarray(stats["selected"])
    valid = selected[np.ptp(x[:, selected], axis=0) > 0]
    if len(valid) >= 2:
        genes = cells.index_select(
            1, torch.as_tensor(valid, dtype=torch.long, device=device)
        )
        reference, _ = _correlation(genes.unsqueeze(0))
        i, j = torch.triu_indices(len(valid), len(valid), offset=1, device=device)
        reference_pairs = reference[0, i, j]

    result = {m: cells.new_empty(len(ids)) for m in (*SLICED_METRICS, *GENE_METRICS)}
    for start in range(0, len(ids), batch_size):
        section = slice(start, start + batch_size)
        rows = ids[section]
        result["variance_mae"][section], result["zero_mae"][section] = _marginal_errors(
            rows, moments, variance, zeros
        )
        result["sw2"][section], result["centered_sw2"][section] = _sliced_errors(
            rows, projected, ordered
        )
        if len(valid) >= 2:
            # _correlation sets a pair to zero if either resampled gene is constant.
            corr, _ = _correlation(genes[rows])
            delta = corr[:, i, j] - reference_pairs
            result["corr_rmse"][section] = delta.square().mean(1).sqrt()
        else:
            result["corr_rmse"][section] = torch.nan
    return {key: values.cpu().numpy() for key, values in result.items()}
