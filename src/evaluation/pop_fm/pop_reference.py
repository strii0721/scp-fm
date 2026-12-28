"""Matched real-cell draws for selected reconstruction scores. Only C is resampled."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.data.pop_fm.pop_dataset import sample_pair
from src.evaluation.pop_fm.metrics.pop_w2 import reference_mean_distances, reference_w2
from src.evaluation.pop_fm.pop_fm_eval import (
    GENE_METRICS,
    MARGINAL_METRICS,
    METRIC_FIELDS,
    SLICED_METRICS,
    ReconstructionEvaluator,
    evaluation_stats,
    project,
    select_metrics,
)
from src.utils.io import atomic_json_save

_BATCHED = frozenset((*SLICED_METRICS, *GENE_METRICS))


def reference_positions(pools, ids, repeats, stream):
    """Positions of C within the two original pools, preserving their input order.

    Returns [round, replicate, side, cell]. Exclude the full X or Y sample of
    the current round. Neither draws nor training seeds change X and Y.
    """
    if len(pools) != 2 or ids.ndim != 3 or not ids.size or ids.dtype.kind not in "iu":
        raise ValueError("Expected two pools and integer sample IDs [2, rounds, cells]")
    for pool in pools:
        if pool.ndim != 1 or pool.dtype.kind not in "iu" or (pool < 0).any():
            raise ValueError("Expected nonnegative cell IDs")
    combined = np.concatenate(pools)
    if len(np.unique(combined)) != len(combined):
        raise ValueError("Reference pools overlap or contain duplicate cells")
    n = ids.shape[-1]
    if n % 2 or ids.shape[0] != 2 or repeats < 1:
        raise ValueError(
            "Expected two pools, positive repeats and an even population size"
        )
    dtype = np.uint16 if max(map(len, pools)) <= 65536 else np.uint32
    positions = np.empty((ids.shape[1], repeats, 2, n // 2), dtype=dtype)
    for side, pool in enumerate(pools):
        for r, excluded in enumerate(ids[side]):
            eligible = np.flatnonzero(~np.isin(pool, excluded))
            if len(eligible) != len(pool) - n or len(eligible) < n // 2:
                raise ValueError("Insufficient unused cells or invalid X/Y IDs")
            rng = np.random.default_rng([*stream, r, side])
            for b in range(repeats):
                positions[r, b, side] = rng.choice(eligible, n // 2, replace=False)
    return positions


def validate_positions(positions, pools, ids, repeats):
    n = ids.shape[-1]
    if (
        positions.shape != (ids.shape[1], repeats, 2, n // 2)
        or positions.dtype.kind != "u"
    ):
        raise ValueError("Unexpected reference array")
    for side, pool in enumerate(pools):
        for r, excluded in enumerate(ids[side]):
            selected = positions[r, :, side]
            if selected.max() >= len(pool) or np.any(
                np.diff(np.sort(selected, axis=1), axis=1) == 0
            ):
                raise ValueError("Repeated or invalid reference cell")
            if np.isin(pool, excluded)[selected].any():
                raise ValueError("Reference overlaps X or Y")


def _correlation(x):
    """Only the training-selected genes enter the pairwise correlation matrix."""
    centered = x - x.mean(dim=1, keepdim=True)
    varying = x.amax(dim=1) > x.amin(dim=1)
    norm = centered.square().sum(dim=1).masked_fill(~varying, 1).sqrt()
    unit = (centered / norm[:, None, :]).masked_fill(~varying[:, None, :], 0)
    return unit.transpose(1, 2) @ unit, varying


def _marginal_references(expression, pools, ids, positions, device, batch_size, names):
    """Compare all genes without constructing [replicate, cell, gene] arrays.

    Each row of the membership matrix selects one real population. Multiplying
    it by per-cell values yields gene-wise sums, squared sums and zero counts.
    Subtract a common offset before computing variance to reduce cancellation.
    """
    pool = np.concatenate(pools)
    x = torch.as_tensor(expression[pool], device=device, dtype=torch.float64)
    n = ids.shape[-1]
    if n < 2 or batch_size < 1:
        raise ValueError("Expected at least two cells and positive batch size")
    values = []
    if "variance_mae" in names:
        centered = x - x.mean(dim=0)
        values.extend([centered, centered.square()])
    if "zero_mae" in names:
        values.append((x == 0).to(x.dtype))
    matrix = torch.cat(values, dim=1)
    genes = x.shape[1]
    del x, values

    def summarize(indices):
        members = matrix.new_zeros((len(indices), len(pool)))
        members.scatter_(1, torch.as_tensor(indices, device=device), 1.0)
        sums = (members @ matrix).split(genes, dim=1)
        stats = {}
        if "variance_mae" in names:
            ss = sums[1] - sums[0].square() / n
            stats["variance_mae"] = ss.clamp_min_(0) / (n - 1)
        if "zero_mae" in names:
            stats["zero_mae"] = sums[-1] / n
        return stats

    order = np.argsort(pool)
    y = summarize(order[np.searchsorted(pool[order], ids[1])])
    result = {m: matrix.new_empty((*positions.shape[:2], 1)) for m in names}
    for r, plan in enumerate(positions):
        draws = plan.astype(np.int64)
        draws[:, 1] += len(pools[0])
        draws = draws.reshape(len(plan), n)
        for start in range(0, len(plan), batch_size):
            part = slice(start, start + batch_size)
            for m, stats in summarize(draws[part]).items():
                result[m][r, part, 0] = (stats - y[m][r]).abs().mean(dim=1)
    return {m: scores.cpu().numpy() for m, scores in result.items()}


def _cache(expression, pool, axes, device, batch_size, sliced, genes):
    """Keep only required projections or genes, preserving double precision."""
    parts = []
    for start in range(0, len(pool), batch_size):
        cells = expression[pool[start : start + batch_size]]
        columns = []
        if sliced:
            columns.append(project(cells, axes))
        if genes:
            columns.append(cells[:, axes["selected"]])
        parts.append(np.concatenate(columns, axis=1, dtype=np.float64))
    return torch.from_numpy(np.concatenate(parts)).to(device)


@torch.inference_mode()
def projected_and_gene_references(
    expression, pools, ids, positions, axes, device, batch_size, *, metrics=None
):
    """Batched Torch calculations for the selected sliced distances and gene errors."""
    metrics = select_metrics(metrics)
    sliced = set(metrics).intersection(SLICED_METRICS)
    marginal = tuple(m for m in MARGINAL_METRICS if m in metrics)
    output = {}
    if marginal:
        output = _marginal_references(
            expression, pools, ids, positions, device, batch_size, marginal
        )
    genes = "corr_rmse" in metrics
    if not sliced and not genes:
        return output
    cache = [
        _cache(expression, pool, axes, device, batch_size, sliced, genes)
        for pool in pools
    ]
    # C draws from both pools. Only Y is a comparison sample.
    lookup = np.argsort(pools[1])
    indices = lookup[np.searchsorted(pools[1][lookup], ids[1])]
    y = cache[1][torch.as_tensor(indices, device=device)]
    dim = axes["directions"].shape[1] if sliced else 0
    if sliced:
        ordered = y[:, :, :dim].transpose(1, 2).contiguous().sort(dim=2).values
    result = {
        m: torch.empty((*positions.shape[:2], 1), dtype=torch.float64, device=device)
        for m in metrics
        if m in sliced or m == "corr_rmse"
    }
    for r, plan in enumerate(positions):
        if genes:
            target, valid = _correlation(y[r : r + 1, :, dim:])
            pairs = torch.triu(valid[0, :, None] & valid[0, None, :], diagonal=1)
            i, j = pairs.nonzero(as_tuple=True)
        indices = torch.as_tensor(plan.astype(np.int64), device=device)
        for start in range(0, len(plan), batch_size):
            section = slice(start, start + batch_size)
            c = torch.cat([cache[s][indices[section, s]] for s in range(2)], dim=1)
            if sliced:
                proj = c[:, :, :dim].transpose(1, 2).contiguous().sort(dim=2).values
                delta = proj - ordered[r]
                if "sw2" in sliced:
                    result["sw2"][r, section, 0] = (
                        delta.square().mean(dim=(1, 2)).sqrt()
                    )
                if "centered_sw2" in sliced:
                    centered = delta - delta.mean(dim=2, keepdim=True)
                    result["centered_sw2"][r, section, 0] = (
                        centered.square().mean(dim=(1, 2)).sqrt()
                    )
            if genes:
                corr, _ = _correlation(c[:, :, dim:])
                delta = corr[:, i, j] - target[:, i, j]
                result["corr_rmse"][r, section, 0] = delta.square().mean(dim=1).sqrt()
    return output | {name: v.cpu().numpy() for name, v in result.items()}


def reference_scores(
    expression, pools, ids, positions, axes, device, batch_size, *, metrics=None
):
    """Return [round, replicate, 1] for C versus Y on each shared draw."""
    metrics = select_metrics(metrics)
    scores = {}
    if _BATCHED.intersection(metrics):
        scores.update(
            projected_and_gene_references(
                expression,
                pools,
                ids,
                positions,
                axes,
                device,
                batch_size,
                metrics=metrics,
            )
        )
    if "mmd2" in metrics:
        from src.evaluation.pop_fm.metrics.pop_mmd import get_bandwidths, reference_mmd2

        scores["mmd2"] = reference_mmd2(
            expression, pools, ids, positions, get_bandwidths(axes), batch_size
        )
    if "w2" in metrics or "centered_w2" in metrics:
        scores["w2"] = reference_w2(expression, pools, ids, positions, batch_size)
    if "mean_l2" in metrics or "centered_w2" in metrics:
        scores.update(
            reference_mean_distances(
                expression,
                pools,
                ids,
                positions,
                batch_size,
                w2=scores["w2"] if "centered_w2" in metrics else None,
            )
        )
    return {m: scores[m] for m in metrics}


def threshold(model_means, reference_means, quantile, *, metric=None):
    """Use the mean error against Y and the empirical quantile of matched C-to-Y means."""
    model, real = (np.asarray(v, dtype=float) for v in (model_means, reference_means))
    if model.shape != (1,) or real.ndim != 2 or real.shape[1:] != model.shape:
        raise ValueError("Expected a single Y score column per replicate")
    if (
        not len(real)
        or not 0 < quantile <= 1
        or any(
            not np.isfinite(a).all() or (metric != "mmd2" and (a < 0).any())
            for a in (model, real)
        )
    ):
        raise ValueError("Invalid model or reference means or quantile")
    rank = math.ceil(len(real) * quantile)
    tau = float(np.sort(real[:, 0])[rank - 1])
    t_model = float(model[0])
    return {
        "holdout": t_model,
        "t_model": t_model,
        "tau": tau,
        "rank": rank,
        "repeats": len(real),
        "quantile": quantile,
        "supported": t_model <= tau,
    }


def validation_check(data, cfg, device, dest, *, metrics=None):
    """Before test scoring, compare batched reference scores with direct scoring."""

    metrics = select_metrics(metrics)
    ev, n = cfg["evaluation"], data.cells
    ref = ev["reference"]
    checks = []
    for li, line in enumerate(data.lines):
        label = min(set(line.valid) - {line.control})
        stream = [ev["seed"], data.case_index, li, 44]
        pool = np.random.default_rng(stream).permutation(line.valid[label])
        pools = tuple(np.sort(x) for x in np.split(pool, [len(pool) // 2]))
        ids = sample_pair(pools, n, 1, [*stream, 0])
        axes = evaluation_stats(line, metrics)
        b = min(4, ref["repeats"])
        pos = reference_positions(pools, ids, b, [*stream, 1])
        validate_positions(pos, pools, ids, b)
        measured = reference_scores(
            line.x, pools, ids, pos, axes, device, ref["batch_size"], metrics=metrics
        )
        c = np.concatenate([pools[s][pos[0, :, s]] for s in range(2)], axis=1)
        y = np.repeat(line.x[ids[1]], b, axis=0)
        scores = ReconstructionEvaluator.score(
            line.x[c], y=y, stats=axes, metrics=metrics
        )
        errors = {}
        for metric in metrics:
            columns = METRIC_FIELDS[metric]
            direct = np.column_stack([scores[k] for k in columns])
            np.testing.assert_allclose(
                measured[metric][0], direct, rtol=1e-5, atol=2e-6
            )
            gap = np.abs(measured[metric][0] - direct)
            errors[metric] = float(np.nanmax(gap)) if np.isfinite(gap).any() else None
        checks.append(
            {
                "line": line.name,
                "condition": label,
                "cells": n,
                "draws": b,
                "max_abs_error": max(
                    (v for v in errors.values() if v is not None), default=None
                ),
                "by_metric": errors,
            }
        )
    atomic_json_save(checks, dest / "validation_check.json")
    print(f"Reference validation passed: {checks}", flush=True)
