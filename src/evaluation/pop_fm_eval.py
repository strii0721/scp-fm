"""EXP_002: paired Pop-FM and pseudobulk reconstruction on held-out cells (§4.3)."""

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
FIELDS = DISTANCES + tuple(
    f"{prefix}_{metric}" for metric in ERRORS for prefix in ("pop", "raw", "delta")
)


def projections(cells, stats):
    """Sorted projections along fixed directions in the train-only PCA space."""
    if cells.ndim != 3 or cells.shape[1] < 2 or not np.isfinite(cells).all():
        raise ValueError("Expected batches of at least two finite expression vectors")
    pcs = (cells - stats["mean"]) @ stats["components"].T
    return np.sort(pcs.astype(np.float64) @ stats["directions"], axis=1)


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
        "sw2": rms(delta),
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
    rows, draws, stats = [], {}, {}
    for index, (line, label, key, ids) in enumerate(sampling_plan(data, cfg)):
        if ids.shape != (2, ev["repeats"], data.cells) or key in draws:
            raise ValueError(f"Invalid draw plan: {key}")
        draws[key] = ids
        if line.name not in stats:
            with np.load(line.stats_path) as file:
                stats[line.name] = dict(file)
        axes = stats[line.name]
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
            pred = features(generated, axes)
            ref = features(line.x[ids[1, section]], axes)
            inputs = projections(x, axes)
            errors = compare(pred, ref)
            errors["generated_holdout_sw2"] = errors.pop("sw2")
            errors["generated_input_sw2"] = rms(pred["projections"] - inputs)
            errors["observed_sw2"] = rms(inputs - ref["projections"])
            for offset in range(len(x)):
                r = start + offset
                measures = {k: float(v[offset]) for k, v in errors.items()}
                if not ref["pairs"][offset].any():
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
    np.savez_compressed(dest / "draws.npz", **draws)
    atomic_json_save(rows, dest / "scores.json")


def _paired_rows(cfg, root, manifest):
    """Check complete pairing before taking any averages or dropping undefined values."""
    from src.cli.run_pop_fm_val import job_id

    if sorted(cfg["methods"]) != ["pop", "raw"]:
        raise ValueError("Reconstruction requires exactly pop and raw")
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
                    for field in (*DISTANCES, *ERRORS):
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
                pop, raw = jobs["pop"][key], jobs["raw"][key]
                fields = ("control", "sample_key", "draw_hash", "noise_hash")
                if any(pop[field] != raw[field] for field in fields) or not np.isclose(
                    pop["observed_sw2"], raw["observed_sw2"], rtol=1e-5, atol=2e-6
                ):
                    raise ValueError(f"Unpaired samples or noise: {case}, {seed}, {key}")
                missing = pop["corr_rmse"] is None
                if missing != (raw["corr_rmse"] is None):
                    raise ValueError(f"Unpaired correlation scores: {key}")
                identity = (pop["draw_hash"], pop["control"], missing)
                if common.setdefault(key, identity) != identity:
                    raise ValueError(f"Inconsistent draws across seeds: {case}, {key}")
                row = {"split": case[0], "case": case, "seed": seed}
                for field in ("line", "condition", "repeat", *fields, *DISTANCES):
                    row[field] = pop[field]
                for metric in ERRORS:
                    a, b = pop[metric], raw[metric]
                    row["pop_" + metric] = a
                    row["raw_" + metric] = b
                    row["delta_" + metric] = None if a is None else a - b
                yield row


def sw2_decision(overall):
    """Compare both Pop-FM distances with the same split-half reference."""
    distances = {name: overall[name] for name in DISTANCES}
    ref = distances["observed_sw2"]
    input_ok = distances["generated_input_sw2"] <= ref
    holdout_ok = distances["generated_holdout_sw2"] <= ref
    return dict(
        **distances, input_ok=input_ok, holdout_ok=holdout_ok, both_ok=input_ok and holdout_ok
    )


def paired_intervals(conditions, lines, ev):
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
                "raw": None,
                "estimate": None,
                "ci": None,
                "conclusion": "not_estimable",
                "missing_lines": missing,
            }
            continue
        means = group_average(valid, ["line"], ["pop_" + metric, "raw_" + metric])
        entry = target_bootstrap(valid, field, lines, ev["bootstrap"], ev["seed"])
        samples[metric] = entry.pop("bootstrap")
        low, high = entry["ci"]
        entry["pop"] = float(np.mean([r["pop_" + metric] for r in means]))
        entry["raw"] = float(np.mean([r["raw_" + metric] for r in means]))
        entry["conclusion"] = "pop" if high < 0 else "pseudobulk" if low > 0 else "inconclusive"
        results[metric] = entry
    return results, samples


def real_report(cfg, root: Path, dest: Path, *, manifest):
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
            for prefix in ("pop", "raw", "delta"):
                row[prefix + "_corr_rmse"] = None

    def primary(row):
        return row["split"] == "B" and not row["control"]

    lines = [entry["name"] for entry in manifest["datasets"]]
    sw2 = sw2_decision(next(r for r in overall if primary(r)))
    paired, bootstrap = paired_intervals(
        [r for r in conditions if primary(r)], lines, cfg["evaluation"]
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
                "raw": entry["raw"],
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
            "sw2": sw2,
            "paired": paired,
            "records": len(rows),
            "skipped_corr_rounds": len(skipped),
            "skipped_corr_rounds_B_perturbed": sum(primary(r) for r in skipped),
        },
        dest / "summary.json",
    )
