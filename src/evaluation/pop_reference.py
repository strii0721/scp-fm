"""Matched real-cell draws for all six reconstruction scores. Only C is resampled."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.data.pop_dataset import sample_pair
from src.evaluation.pop_fm_eval import METRIC_FIELDS, ReconstructionEvaluator, project
from src.evaluation.pop_w2 import reference_w2
from src.utils.io import atomic_json_save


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
        raise ValueError("Expected two pools, positive repeats and an even population size")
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
    if positions.shape != (ids.shape[1], repeats, 2, n // 2) or positions.dtype.kind != "u":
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


def _gene_summary(x):
    """Batch statistics on selected genes, matching the direct NumPy model scores."""
    centered = x - x.mean(dim=1, keepdim=True)
    ss = centered.square().sum(dim=1)
    varying = x.amax(dim=1) > x.amin(dim=1)
    norm = ss.masked_fill(~varying, 1).sqrt()
    unit = (centered / norm[:, None, :]).masked_fill(~varying[:, None, :], 0)
    corr = unit.transpose(1, 2) @ unit
    zero = (x == 0).sum(dim=1, dtype=x.dtype) / x.shape[1]
    return ss / (x.shape[1] - 1), zero, corr, varying


def _target(x):
    variance, zero, corr, varying = _gene_summary(x)
    valid = varying[0]
    pairs = torch.triu(valid[:, None] & valid[None, :], diagonal=1).nonzero(as_tuple=True)
    return variance, zero, corr, pairs


def _gene_errors(summary, target):
    variance, zero, corr, _ = summary
    var_target, zero_target, corr_target, (i, j) = target
    # No eligible pairs on this side yields NaN for every C in the round.
    return {
        "variance_mae": (variance - var_target).abs().mean(dim=1),
        "zero_mae": (zero - zero_target).abs().mean(dim=1),
        "corr_rmse": (corr[:, i, j] - corr_target[:, i, j]).square().mean(dim=1).sqrt(),
    }


def _cache(expression, pool, axes, device, batch_size):
    """Keep projections and selected genes, never a [replicate, cell, all genes] tensor."""
    parts = []
    for start in range(0, len(pool), batch_size):
        cells = expression[pool[start : start + batch_size]]
        parts.append(np.concatenate([project(cells, axes), cells[:, axes["selected"]]], axis=1))
    return torch.from_numpy(np.concatenate(parts)).to(device)


@torch.inference_mode()
def projected_and_gene_references(expression, pools, ids, positions, axes, device, batch_size):
    """Batched Torch calculations for the two sliced distances and three gene errors."""
    cache = [_cache(expression, pool, axes, device, batch_size) for pool in pools]
    fixed = []
    for side, pool in enumerate(pools):
        lookup = np.argsort(pool)
        indices = lookup[np.searchsorted(pool[lookup], ids[side])]
        fixed.append(cache[side][torch.as_tensor(indices, device=device)])
    dim = axes["directions"].shape[1]
    ordered = [v[:, :, :dim].transpose(1, 2).contiguous().sort(dim=2).values for v in fixed]
    result = {
        metric: torch.empty(
            (*positions.shape[:2], len(columns)), dtype=torch.float64, device=device
        )
        for metric, columns in METRIC_FIELDS.items()
        if metric != "w2"
    }
    for r, plan in enumerate(positions):
        targets = [_target(v[r : r + 1, :, dim:]) for v in fixed]
        indices = torch.as_tensor(plan.astype(np.int64), device=device)
        for start in range(0, len(plan), batch_size):
            section = slice(start, start + batch_size)
            c = torch.cat([cache[s][indices[section, s]] for s in range(2)], dim=1)
            proj = c[:, :, :dim].transpose(1, 2).contiguous().sort(dim=2).values
            # Reuse projections and correlation matrices of C across both sides.
            summary = _gene_summary(c[:, :, dim:])
            for side, target in enumerate(targets):
                delta = proj - ordered[side][r]
                result["sw2"][r, section, side] = delta.square().mean(dim=(1, 2)).sqrt()
                centered = delta - delta.mean(dim=2, keepdim=True)
                result["centered_sw2"][r, section, side] = centered.square().mean(dim=(1, 2)).sqrt()
                for metric, values in _gene_errors(summary, target).items():
                    result[metric][r, section, side] = values
    return {name: v.cpu().numpy() for name, v in result.items()}


def reference_scores(expression, pools, ids, positions, axes, device, batch_size):
    """Return [round, replicate, X/Y] for every metric using the same C draws."""
    scores = projected_and_gene_references(expression, pools, ids, positions, axes, device, batch_size)
    scores["w2"] = reference_w2(expression, pools, ids, positions, batch_size)
    return scores


def threshold(model_means, reference_means, quantile):
    """Take the larger of the two means for the model and for each real replicate."""
    model, real = (np.asarray(v, dtype=float) for v in (model_means, reference_means))
    if model.shape != (2,) or real.ndim != 2 or real.shape[1:] != model.shape:
        raise ValueError("Expected X and Y score columns per replicate")
    if (
        not len(real)
        or not 0 < quantile <= 1
        or any(not np.isfinite(a).all() or (a < 0).any() for a in (model, real))
    ):
        raise ValueError("Invalid model or reference means or quantile")
    rank = math.ceil(len(real) * quantile)
    tau = float(np.sort(real.max(axis=1))[rank - 1])
    t_model = float(model.max())
    return {
        "input": float(model[0]),
        "holdout": float(model[1]),
        "t_model": t_model,
        "tau": tau,
        "rank": rank,
        "repeats": len(real),
        "quantile": quantile,
        "supported": t_model <= tau,
    }


def validation_check(data, cfg, device, dest):
    """Before test scoring, compare batched reference scores with direct scoring."""

    ev, n = cfg["evaluation"], data.cells
    ref = ev["reference"]
    checks = []
    for li, line in enumerate(data.lines):
        label = min(set(line.valid) - {line.control})
        stream = [ev["seed"], data.case_index, li, 44]
        pool = np.random.default_rng(stream).permutation(line.valid[label])
        pools = tuple(np.sort(x) for x in np.split(pool, [len(pool) // 2]))
        ids = sample_pair(pools, n, 1, [*stream, 0])
        with np.load(line.stats_path) as f:
            axes = dict(f)
        b = min(4, ref["repeats"])
        pos = reference_positions(pools, ids, b, [*stream, 1])
        validate_positions(pos, pools, ids, b)
        measured = reference_scores(line.x, pools, ids, pos, axes, device, ref["batch_size"])
        c = np.concatenate([pools[s][pos[0, :, s]] for s in range(2)], axis=1)
        x, y = [np.repeat(line.x[side], b, axis=0) for side in ids]
        scores = ReconstructionEvaluator.score(line.x[c], x, y, axes)
        errors = {}
        for metric, columns in METRIC_FIELDS.items():
            direct = np.column_stack([scores[k] for k in columns])
            np.testing.assert_allclose(measured[metric][0], direct, rtol=1e-5, atol=2e-6)
            gap = np.abs(measured[metric][0] - direct)
            errors[metric] = float(np.nanmax(gap)) if np.isfinite(gap).any() else None
        checks.append(
            {
                "line": line.name,
                "condition": label,
                "cells": n,
                "draws": b,
                "max_abs_error": max(v for v in errors.values() if v is not None),
                "by_metric": errors,
            }
        )
    atomic_json_save(checks, dest / "validation_check.json")
    print(f"Reference validation passed: {checks}", flush=True)
