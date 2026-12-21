"""Frozen reconstruction and paired comparisons for EXP_002 through EXP_004."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data.pop_dataset import sampling_plan
from src.evaluation.pop_stats import group_average, target_bootstrap
from src.utils.io import atomic_json_save

ERRORS = ("centered_sw2", "variance_mae", "zero_mae", "corr_rmse")
DISTANCES = ("generated_input_sw2", "generated_holdout_sw2", "observed_sw2")
FIELDS = tuple(f"{prefix}_{metric}" for metric in ERRORS for prefix in ("pop", "baseline", "delta"))


def project(cells, stats):
    pcs = (cells - stats["mean"]) @ stats["components"].T
    return pcs.astype(np.float64) @ stats["directions"]


def projections(cells, stats):
    """Sorted projections along fixed directions in the train-only PCA space."""
    if cells.ndim != 3 or cells.shape[1] < 2 or not np.isfinite(cells).all():
        raise ValueError("Expected batches of at least two finite expression vectors")
    return np.sort(project(cells, stats), axis=1)


def features(cells, stats):
    """Compute population-level statistics for the selected genes in expression space."""
    x = cells[..., stats["selected"]].astype(np.float64)
    centered = x - x.mean(axis=1, keepdims=True)
    squared = np.sum(centered**2, axis=1)
    valid = np.ptp(x, axis=1) > 0
    unit = centered / np.sqrt(np.where(valid, squared, 1.0))[:, None, :]
    # A constant generated gene has correlation zero with every other gene.
    unit *= valid[:, None, :]
    correlation = unit.transpose(0, 2, 1) @ unit
    i, j = np.triu_indices(x.shape[-1], k=1)
    return {
        "projections": projections(cells, stats),
        "variance": squared / (x.shape[1] - 1),
        "zero": np.mean(x == 0, axis=1),
        "corr": correlation[:, i, j],
        "pairs": valid[:, i] & valid[:, j],
    }


def rms(delta):
    return np.sqrt(np.mean(delta**2, axis=(1, 2)))


def compare(generated, reference):
    """Only Y determines the set of valid gene pairs for both methods."""
    delta = generated["projections"] - reference["projections"]
    # Per-direction shifts commute with sorting, so center after projection.
    mask = reference["pairs"]
    n = mask.sum(axis=1)
    ss = (((generated["corr"] - reference["corr"]) ** 2) * mask).sum(axis=1)
    return {
        "centered_sw2": rms(delta - delta.mean(axis=1, keepdims=True)),
        "variance_mae": np.abs(generated["variance"] - reference["variance"]).mean(axis=1),
        "zero_mae": np.abs(generated["zero"] - reference["zero"]).mean(axis=1),
        "corr_rmse": np.sqrt(np.divide(ss, n, out=np.full_like(ss, np.nan), where=n > 0)),
    }


@torch.inference_mode()
def evaluate(model, data, cfg, seed, dest, device):
    """Only the input cells and Gaussian noise enter the frozen model."""
    model.eval()
    ev = cfg["evaluation"]
    rows, draws, stats, references = [], {}, {}, {}
    absolute = ev["task"] == "reconstruction"
    if absolute:
        from src.evaluation.pop_reference import (
            reference_distances,
            reference_positions,
            validate_positions,
            validation_check,
        )

        validation_check(data, cfg, device, dest)
        refspec = ev["reference"]
    for index, (line, label, key, ids) in enumerate(sampling_plan(data, cfg)):
        if ids.shape != (2, ev["repeats"], data.cells) or key in draws:
            raise ValueError(f"Invalid draw plan: {key}")
        draws[key] = ids
        if line.name not in stats:
            with np.load(line.stats_path) as file:
                stats[line.name] = dict(file)
        axes = stats[line.name]
        if absolute and label != line.control:
            pools = line.test[label]
            pos = reference_positions(
                pools, ids, refspec["repeats"], [ev["seed"], seed, data.case_index, index, 83]
            )
            validate_positions(pos, pools, ids, refspec["repeats"])
            references[key + "_positions"] = pos
            references[key + "_sw2"] = reference_distances(
                line, pools, ids, pos, axes, device, refspec["batch_size"]
            )
        # Independent of the method. Both models see the same noise at a given seed.
        rng = np.random.default_rng([ev["seed"], seed, data.case_index, index, 20])
        for start in range(0, ev["repeats"], ev["batch_size"]):
            section = slice(start, start + ev["batch_size"])
            x = line.x[ids[0, section]]
            z = rng.standard_normal(x.shape, dtype=np.float32)
            generated = (
                model.reconstruct_from_population(
                    torch.from_numpy(x).to(device),
                    data.cells,
                    ev["ode_steps"],
                    ev["ode_method"],
                    noise=torch.from_numpy(z).to(device),
                )
                .cpu()
                .numpy()
            )
            if absolute:
                pred = projections(generated, axes)
                errors = {
                    "generated_input_sw2": rms(pred - projections(x, axes)),
                    "generated_holdout_sw2": rms(pred - projections(line.x[ids[1, section]], axes)),
                }
            else:
                ref = features(line.x[ids[1, section]], axes)
                errors = compare(features(generated, axes), ref)
            for offset in range(len(x)):
                r = start + offset
                measures = {k: float(v[offset]) for k, v in errors.items()}
                if not absolute and not ref["pairs"][offset].any():
                    measures["corr_rmse"] = None
                if any(v is not None and not np.isfinite(v) for v in measures.values()):
                    raise FloatingPointError(f"Non-finite error: {key}, round {r}")
                rows.append(
                    {
                        "line": line.name,
                        "condition": label,
                        "control": label == line.control,
                        "repeat": r,
                        "sample_key": key,
                        "draw_hash": hashlib.sha256(ids[:, r].tobytes()).hexdigest(),
                        "noise_hash": hashlib.sha256(z[offset]).hexdigest(),
                        **measures,
                    }
                )
        print(f"{data.case} {line.name} {label}: {ev['repeats']} rounds scored", flush=True)
    if absolute:
        np.savez(dest / "references.npz", **references)
    np.savez_compressed(dest / "draws.npz", **draws)
    atomic_json_save(rows, dest / "scores.json")


def _paired_rows(cfg, root, manifest):
    """Check complete pairing before taking any averages or dropping undefined values."""
    from src.cli.run_pop_fm_val import job_id

    baseline = cfg["methods"][1]
    if cfg["methods"][0] != "pop" or baseline not in ("raw", "nonlinear"):
        raise ValueError("Expected Pop-FM and a mean-based baseline")
    for case in cfg["cases"]:
        expected = {
            (entry["name"], label, r)
            for entry in manifest["datasets"]
            for label in entry["reports"][case]["candidates"]
            for r in range(cfg["evaluation"]["repeats"])
        }
        common = {}
        for seed in cfg["seeds"]:
            jobs = {}
            for method in cfg["methods"]:
                path = root / job_id((case, seed, method)) / "scores.json"
                scores = json.loads(path.read_text(encoding="utf-8"))
                for record in scores:
                    for field in ERRORS:
                        value = record[field]
                        if field == "corr_rmse" and value is None:
                            continue
                        if value is None or not np.isfinite(value) or value < 0:
                            raise ValueError(f"Invalid {field} in {path}")
                by_draw = {(r["line"], r["condition"], r["repeat"]): r for r in scores}
                if len(by_draw) != len(scores) or set(by_draw) != expected:
                    raise ValueError(f"Missing, unexpected or duplicate draws in {path}")
                jobs[method] = by_draw
            for key in sorted(expected):
                pop, ref = jobs["pop"][key], jobs[baseline][key]
                fields = ("control", "sample_key", "draw_hash", "noise_hash")
                if any(pop[field] != ref[field] for field in fields) or (
                    pop["control"] != (key[1] == cfg["preprocess"]["control_label"])
                ):
                    raise ValueError(f"Unpaired samples or noise: {case}, {seed}, {key}")
                missing = pop["corr_rmse"] is None
                if missing != (ref["corr_rmse"] is None):
                    raise ValueError(f"Unpaired correlation scores: {key}")
                identity = (pop["draw_hash"], pop["control"], missing)
                if common.setdefault(key, identity) != identity:
                    raise ValueError(f"Inconsistent draws across seeds: {case}, {key}")
                row = {"split": case[0], "case": case, "seed": seed}
                for field in ("line", "condition", "repeat", *fields):
                    row[field] = pop[field]
                for metric in ERRORS:
                    a, b = pop[metric], ref[metric]
                    row["pop_" + metric] = a
                    row["baseline_" + metric] = b
                    row["delta_" + metric] = None if a is None else a - b
                yield row


def paired_intervals(conditions, lines, ev, baseline):
    """Point estimates and individual 95% intervals for the four paired differences."""
    results, samples = {}, {}
    for metric in ERRORS:
        field = "delta_" + metric
        valid = [r for r in conditions if r[field] is not None]
        missing = sorted(set(lines) - {r["line"] for r in valid})
        if missing:
            # Do not silently redefine the estimand by dropping a cell line.
            results[metric] = {
                "pop": None,
                "baseline": None,
                "estimate": None,
                "ci": None,
                "conclusion": "not_estimable",
                "missing_lines": missing,
            }
            continue
        means = group_average(valid, ["line"], ["pop_" + metric, "baseline_" + metric])
        entry = target_bootstrap(valid, field, lines, ev["bootstrap"], ev["seed"])
        samples[metric] = entry.pop("bootstrap")
        low, high = entry["ci"]
        entry["pop"] = float(np.mean([r["pop_" + metric] for r in means]))
        entry["baseline"] = float(np.mean([r["baseline_" + metric] for r in means]))
        entry["conclusion"] = "pop" if high < 0 else baseline if low > 0 else "inconclusive"
        results[metric] = entry
    return results, samples


def comparison_report(cfg, root: Path, dest: Path, *, manifest):
    """Aggregate rounds, seeds, conditions and lines in the order specified in §4.1.5."""
    from src.cli.eval_pop_fm import write_csv

    rows = list(_paired_rows(cfg, root, manifest))
    keys = ["split", "control"]
    by_seed = group_average(rows, keys + ["line", "condition", "case", "seed"], FIELDS)
    conditions = group_average(by_seed, keys + ["line", "condition"], FIELDS)
    by_line = group_average(conditions, keys + ["line"], FIELDS)
    overall = group_average(by_line, keys, FIELDS)
    # Missing all valid pairs throughout a cell line prevents a three-line average.
    for row in overall:
        if any(r["delta_corr_rmse"] is None and all(r[k] == row[k] for k in keys) for r in by_line):
            for prefix in ("pop", "baseline", "delta"):
                row[prefix + "_corr_rmse"] = None

    def primary(row):
        return row["split"] == "B" and not row["control"]

    lines = [entry["name"] for entry in manifest["datasets"]]
    paired, bootstrap = paired_intervals(
        [r for r in conditions if primary(r)], lines, cfg["evaluation"], cfg["methods"][1]
    )
    # The same Y is used across methods and seeds. Count each shared round once.
    skip_keys = ("split", "case", "line", "condition", "control", "repeat")
    skipped = [
        {k: r[k] for k in skip_keys}
        for r in rows
        if r["delta_corr_rmse"] is None and r["seed"] == cfg["seeds"][0]
    ]
    interval_rows = []
    for metric, entry in paired.items():
        low, high = entry["ci"] or (None, None)
        interval_rows.append(
            {
                "metric": metric,
                "pop": entry["pop"],
                "baseline": entry["baseline"],
                "delta": entry["estimate"],
                "ci_low": low,
                "ci_high": high,
                "conclusion": entry["conclusion"],
            }
        )
    for name, table in [
        ("draws", rows),
        ("seeds", by_seed),
        ("conditions", conditions),
        ("cell_lines", by_line),
        ("overall", overall),
        ("intervals", interval_rows),
    ]:
        write_csv(dest / f"{name}.csv", table)
    # Preserve column names even when no correlation rounds were skipped.
    with (dest / "skipped_corr.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=skip_keys)
        writer.writeheader()
        writer.writerows(skipped)
    np.savez_compressed(dest / "bootstrap.npz", **bootstrap)
    atomic_json_save(
        {
            "decision_split": "B",
            "cells": cfg["cells"],
            "overall": overall,
            "baseline": cfg["methods"][1],
            "paired": paired,
            "records": len(rows),
            "skipped_corr_rounds": len(skipped),
            "skipped_corr_rounds_B_perturbed": sum(primary(r) for r in skipped),
        },
        dest / "summary.json",
    )
