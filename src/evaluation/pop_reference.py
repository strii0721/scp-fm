"""Empirical reference for EXP_002. Only C changes across reference replicates."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.data.pop_dataset import sample_pair
from src.utils.io import atomic_json_save


def reference_positions(pools, ids, repeats, stream):
    """Positions of C within the two original pools, in ascending raw-row order.

    Returns [round, replicate, side, cell]. Exclude the full X or Y sample of
    the current round. Neither draws nor training seeds change X and Y.
    """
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


@torch.inference_mode()
def reference_distances(line, pools, ids, positions, axes, device, batch_size):
    """Cache per-cell projections. Sort 128 cells independently in each direction."""
    from src.evaluation.pop_fm_eval import project

    cache, fixed = [], []
    for side, pool in enumerate(pools):
        # Never allocate a full condition-by-gene dense copy for a large condition.
        values = np.concatenate(
            [project(line.x[pool[i : i + 512]], axes) for i in range(0, len(pool), 512)]
        )
        cache.append(torch.from_numpy(values).to(device))
        lookup = np.argsort(pool)
        indices = lookup[np.searchsorted(pool[lookup], ids[side])]
        fixed.append(
            torch.from_numpy(np.sort(values[indices], axis=1).transpose(0, 2, 1).copy()).to(device)
        )
    out = torch.empty((*positions.shape[:2], 2), dtype=torch.float64, device=device)
    for r, plan in enumerate(positions):
        indices = torch.from_numpy(plan.astype(np.int64)).to(device)
        for i in range(0, len(plan), batch_size):
            section = slice(i, i + batch_size)
            both = torch.cat([cache[s][indices[section, s]] for s in range(2)], dim=1)
            sorted_values = both.transpose(1, 2).contiguous().sort(dim=-1).values
            for side in range(2):
                out[r, section, side] = (
                    (sorted_values - fixed[side][r]).square().mean(dim=(1, 2)).sqrt()
                )
    return out.cpu().numpy()


def threshold(model_means, reference_means, quantile):
    """Both inputs are already averaged within lines, then equally across lines."""
    model_means, reference_means = map(np.asarray, (model_means, reference_means))
    if model_means.shape != (2,) or reference_means.ndim != 2 or reference_means.shape[1] != 2:
        raise ValueError("Expected one pair of model means and paired real means per replicate")
    if (
        not len(reference_means)
        or not 0 < quantile <= 1
        or any(not np.isfinite(a).all() or (a < 0).any() for a in (model_means, reference_means))
    ):
        raise ValueError("Invalid SW2 means or quantile")
    t_real = reference_means.max(axis=1)
    rank = math.ceil(len(t_real) * quantile)
    tau = float(np.sort(t_real)[rank - 1])
    t_model = float(model_means.max())
    return {
        "input": float(model_means[0]),
        "holdout": float(model_means[1]),
        "t_model": t_model,
        "tau": tau,
        "rank": rank,
        "repeats": len(t_real),
        "quantile": quantile,
        "supported": t_model <= tau,
    }


def validation_check(data, cfg, device, dest):
    """Before test scoring, compare the production reference path to direct CPU sorting."""
    from src.evaluation.pop_fm_eval import projections, rms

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
        measured = reference_distances(line, pools, ids, pos, axes, device, ref["batch_size"])[0]
        c = np.concatenate([pools[s][pos[0, :, s]] for s in range(2)], axis=1)
        pc = projections(line.x[c], axes)
        direct = np.stack([rms(pc - projections(line.x[side], axes)) for side in ids], axis=1)
        np.testing.assert_allclose(measured, direct, rtol=1e-5, atol=2e-6)
        checks.append(
            {
                "line": line.name,
                "condition": label,
                "cells": n,
                "max_abs_error": float(np.max(np.abs(measured - direct))),
                "draws": b,
            }
        )
    atomic_json_save(checks, dest / "validation_check.json")
    print(f"Reference validation passed: {checks}", flush=True)


def reconstruction_report(cfg, root, dest, manifest):
    """Aggregate paired SW2 columns first, then take the maximum across columns."""
    import json

    from src.cli.eval_pop_fm import write_csv
    from src.cli.run_pop_fm_val import job_id
    from src.evaluation.pop_fm_eval import DISTANCES
    from src.evaluation.pop_stats import group_average

    ev = cfg["evaluation"]
    ref = ev["reference"]
    control = cfg["preprocess"]["control_label"]
    fields = list(DISTANCES[:2])
    rows, empirical = [], {}
    for case in cfg["cases"]:
        expected = {
            (entry["name"], label, r)
            for entry in manifest["datasets"]
            for label in entry["reports"][case]["candidates"]
            for r in range(ev["repeats"])
        }
        for seed in cfg["seeds"]:
            path = root / job_id((case, seed, "pop"))
            scores = json.loads((path / "scores.json").read_text())
            if (
                len(scores) != len(expected)
                or {(r["line"], r["condition"], r["repeat"]) for r in scores} != expected
            ):
                raise ValueError(f"Missing or duplicate reconstruction rounds in {path}")
            keys = {}
            for item in scores:
                if item["control"] != (item["condition"] == control) or any(
                    not np.isfinite(item[f]) or item[f] < 0 for f in fields
                ):
                    raise ValueError(f"Invalid reconstruction data in {path}")
                rows.append(dict(case=case, seed=seed, **item))
                if not item["control"]:
                    keys[item["sample_key"]] = (item["line"], item["condition"])
            with np.load(path / "references.npz") as archive:
                for key, name in keys.items():
                    values = archive[key + "_sw2"]
                    if (
                        values.shape != (ev["repeats"], ref["repeats"], 2)
                        or not np.isfinite(values).all()
                        or (values < 0).any()
                    ):
                        raise ValueError("Incomplete or invalid reference scores")
                    empirical.setdefault(name, []).append(values.mean(axis=0))
    if any(len(x) != len(cfg["seeds"]) for x in empirical.values()):
        raise ValueError("Unexpected number of seeds for reference")
    seeds = group_average(rows, ["control", "line", "case", "condition", "seed"], fields)
    conditions = group_average(seeds, ["control", "line", "condition"], fields)
    lines = group_average(conditions, ["control", "line"], fields)
    overall = group_average([row for row in lines if not row["control"]], [], fields)[0]
    line_means = {
        entry["name"]: np.mean(
            [
                np.mean(values, axis=0)
                for (line, _), values in empirical.items()
                if line == entry["name"]
            ],
            axis=0,
        )
        for entry in manifest["datasets"]
    }
    real = np.mean(list(line_means.values()), axis=0)
    decision = threshold([overall[f] for f in fields], real, ref["quantile"])
    reference_table = [
        {"replicate": i + 1, "input": float(x), "holdout": float(y), "t_real": float(max(x, y))}
        for i, (x, y) in enumerate(real)
    ]
    for name, table in [
        ("draws", rows),
        ("seeds", seeds),
        ("conditions", conditions),
        ("cell_lines", lines),
        ("overall", [decision]),
        ("reference", reference_table),
    ]:
        write_csv(dest / f"{name}.csv", table)
    np.savez_compressed(dest / "reference_by_line.npz", **line_means)
    atomic_json_save(
        {
            "records": len(rows),
            "cells": cfg["cells"],
            "sw2": decision,
            "conditions": len(empirical),
            "controls": [row for row in lines if row["control"]],
        },
        dest / "summary.json",
    )
