"""Aggregate paired real and generated scores for the selected reconstruction metrics."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from src.evaluation.pop_fm.metrics.pop_stats import group_average
from src.evaluation.pop_fm.pop_fm_eval import (
    METRIC_FIELDS,
    SCORE_FIELDS,
    select_metrics,
)
from src.evaluation.pop_fm.pop_reference import threshold
from src.utils.io import atomic_json_save

CORRELATION = METRIC_FIELDS["corr_rmse"][0]


def round_means(metric, model, reference, count):
    """Keep paired valid rounds, reducing no other axis (especially not replicates)."""
    width = len(METRIC_FIELDS[metric])
    if model.ndim != 2 or model.shape[1] != width or reference.shape != (len(model), count, width):
        raise ValueError(f"Incomplete {metric} reference")
    missing = np.isnan(model)
    if (
        (missing.any() and metric != "corr_rmse")
        or (np.isnan(reference) != missing[:, None, :]).any()
        or any(
            np.isinf(a).any() or (metric != "mmd2" and (a < 0).any()) for a in (model, reference)
        )
    ):
        raise ValueError(f"Invalid or unpaired {metric} scores")
    # The eligible Y gene pairs apply equally to the model and every C.
    valid = ~missing[:, 0]
    if not valid.any():
        return None
    return model[valid].mean(axis=0), reference[valid].mean(axis=0)


def unavailable(spec):
    """No eligible gene pairs. A null decision must not be counted as a failure."""
    return {
        "holdout": None,
        "t_model": None,
        "tau": None,
        "rank": None,
        "repeats": spec["repeats"],
        "quantile": spec["quantile"],
        "supported": None,
    }


def _read_runs(cfg, root, manifest, names):
    """Average rounds within each condition/seed, keeping each C replicate separate."""
    from src.cli.pop_fm.run_pop_fm_val import job_id

    fields = {col for m in names for col in METRIC_FIELDS[m]}
    ev = cfg["evaluation"]
    repeats = ev["repeats"]
    count = ev["reference"]["repeats"]
    control = cfg["preprocess"]["control_label"]
    (method,) = cfg["methods"]
    rows, draws = [], {}
    real = defaultdict(list)
    for case in cfg["cases"]:
        expected = {
            (entry["name"], label, r)
            for entry in manifest["datasets"]
            for label in entry["reports"][case]["candidates"]
            if label != control
            for r in range(repeats)
        }
        for seed in cfg["seeds"]:
            path = root / job_id((case, seed, method))
            scores = json.loads((path / "scores.json").read_text())
            keys = {(r["line"], r["condition"], r["repeat"]) for r in scores}
            if len(scores) != len(expected) or keys != expected:
                raise ValueError(f"Missing or duplicate reconstruction rounds in {path}")
            grouped = defaultdict(dict)
            for item in scores:
                name = item["line"], item["condition"]
                r = item["repeat"]
                if item.get("control", False):
                    raise ValueError(f"Unexpected control in {path}")
                for field in fields:
                    if field not in item:
                        raise ValueError(f"Missing reconstruction score {field} in {path}")
                    value = item[field]
                    if field == CORRELATION and value is None:
                        continue
                    if (
                        value is None
                        or not np.isfinite(value)
                        or (field not in METRIC_FIELDS["mmd2"] and value < 0)
                    ):
                        raise ValueError(f"Invalid {field} in {path}")
                missing = CORRELATION in fields and item[CORRELATION] is None
                identity = case, item["sample_key"], item["draw_hash"], missing
                if draws.setdefault((*name, r), identity) != identity:
                    raise ValueError(f"Inconsistent samples or missing correlations in {path}")
                rows.append(
                    dict(
                        case=case,
                        seed=seed,
                        **{k: v for k, v in item.items() if k not in SCORE_FIELDS or k in fields},
                    )
                )
                grouped[name][r] = item
            with np.load(path / "references.npz") as archive:
                for name, batch in grouped.items():
                    key = batch[0]["sample_key"]
                    if any(row["sample_key"] != key for row in batch.values()):
                        raise ValueError(f"Inconsistent sample key in {path}")
                    for metric in names:
                        columns = METRIC_FIELDS[metric]
                        model = np.asarray(
                            [[batch[r][col] for col in columns] for r in range(repeats)],
                            dtype=float,
                        )
                        means = round_means(metric, model, archive[f"{key}_{metric}"], count)
                        if means is not None:
                            real[metric, *name].append(means[1])

    if any(len(x) != len(cfg["seeds"]) for x in real.values()):
        raise ValueError("Unexpected number of reference seeds")
    return rows, {key: np.mean(values, axis=0) for key, values in real.items()}


def _decisions(conditions, lines, real, spec, names=tuple(METRIC_FIELDS)):
    """Weight conditions equally within lines and lines equally in the final estimates."""
    metrics, reference_rows, sw2_lines = {}, [], {}
    for metric in names:
        columns = METRIC_FIELDS[metric]
        line_refs = {}
        for row in lines:
            name = row["line"]
            parts = [
                real[metric, name, r["condition"]]
                for r in conditions
                if r["line"] == name and all(r[col] is not None for col in columns)
            ]
            if parts:
                line_refs[name] = np.mean(parts, axis=0)
        missing = [row["line"] for row in lines if row["line"] not in line_refs]
        if missing:
            # There is no common estimand if a whole line lacks a valid Y pair.
            if metric != "corr_rmse":
                raise ValueError(f"Missing reference lines for {metric}: {missing}")
            metrics[metric] = dict(unavailable(spec), missing_lines=missing)
            continue
        model = np.mean([[row[col] for col in columns] for row in lines], axis=0)
        ref = np.mean(list(line_refs.values()), axis=0)
        metrics[metric] = threshold(model, ref, spec["quantile"], metric=metric)
        if metric == "sw2":
            sw2_lines = line_refs
        for b, score in enumerate(ref, 1):
            reference_rows.append(
                {
                    "metric": metric,
                    "replicate": b,
                    "holdout": float(score[0]),
                    "t_real": float(score[0]),
                }
            )
    return metrics, reference_rows, sw2_lines


def reconstruction_report(cfg, root, dest, manifest, *, metrics=None):
    """Report each holdout metric and its matched C-to-Y empirical reference."""
    from src.cli.pop_fm.eval_pop_fm import write_csv

    names = select_metrics(cfg["evaluation"].get("metrics") if metrics is None else metrics)
    fields = tuple(col for m in names for col in METRIC_FIELDS[m])
    rows, real = _read_runs(cfg, root, manifest, names)
    seeds = group_average(rows, ["line", "case", "condition", "seed"], fields)
    conditions = group_average(seeds, ["line", "condition"], fields)
    lines = group_average(conditions, ["line"], fields)
    if not lines or {r["line"] for r in lines} != {d["name"] for d in manifest["datasets"]}:
        raise ValueError("Incomplete set of evaluation lines")
    metrics, references, sw2_lines = _decisions(
        conditions, lines, real, cfg["evaluation"]["reference"], names
    )
    skipped = [
        {k: row[k] for k in ("case", "line", "condition", "repeat")}
        for row in rows
        if CORRELATION in fields and row[CORRELATION] is None and row["seed"] == cfg["seeds"][0]
    ]
    sw2_references = [
        {k: v for k, v in r.items() if k != "metric"} for r in references if r["metric"] == "sw2"
    ]
    for name, table in [
        ("draws", rows),
        ("seeds", seeds),
        ("conditions", conditions),
        ("cell_lines", lines),
        ("metrics", [dict(metric=k, **v) for k, v in metrics.items()]),
        ("metric_references", references),
    ]:
        write_csv(dest / f"{name}.csv", table)
    if "sw2" in metrics:
        write_csv(dest / "overall.csv", [metrics["sw2"]])
        write_csv(dest / "reference.csv", sw2_references)
        np.savez_compressed(dest / "reference_by_line.npz", **sw2_lines)
    summary = {
        "records": len(rows),
        "cells": cfg["cells"],
        "conditions": len(conditions),
        "metrics": metrics,
    }
    if "sw2" in metrics:
        summary["sw2"] = metrics["sw2"]
    if "corr_rmse" in metrics:
        summary["skipped_corr_rounds"] = len(skipped)
    atomic_json_save(summary, dest / "summary.json")
    return summary
