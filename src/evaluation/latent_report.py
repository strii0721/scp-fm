"""EXP_001. Summarize Pop-FM distance increases over draws, seeds and target genes."""

from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict

import numpy as np

from src.cli.eval_pop_fm import write_csv
from src.cli.run_pop_fm_val import job_id
from src.evaluation.pop_stats import group_average, target_bootstrap
from src.utils.io import atomic_json_save

DISTANCES = ("Wc", "W0", "W", "D")
FIELDS = (*DISTANCES, "R")


def summarize_rounds(rows):
    """Compute one ratio per seed from the mean distances, never the mean of ratios."""
    out = {k: float(np.mean([r[k] for r in rows])) for k in DISTANCES}
    out["R"] = (out["D"] - out["W"]) / out["W"] if out["W"] else None
    return out


def read_job(cfg, path, job, manifest):
    case, seed, method = job
    ev = cfg["evaluation"]
    expected = {
        (entry["name"], target, n): f"line{li}_condition{j}"
        for li, entry in enumerate(manifest["datasets"])
        for j, target in enumerate(sorted(entry["reports"][case]["candidates"]))
        if target != cfg["preprocess"]["control_label"]
        for n in ev["sizes"]
    }
    rows = json.loads((path / "scores.json").read_text())
    groups = defaultdict(list)
    for row in rows:
        key = row["line"], row["condition"], row["cells"]
        if key not in expected or expected[key] != row["sample_key"]:
            raise ValueError(f"Unexpected sample {key}")
        if any(not np.isfinite(row[k]) or row[k] < 0 for k in DISTANCES):
            raise ValueError(f"Invalid distance for {key}")
        if row["W"] != (row["Wc"] + row["W0"]) / 2:
            raise ValueError(f"Inconsistent W for {key}")
        row.update(split=case[0], case=case, method=method, seed=seed)
        groups[key].append(row)
    if set(groups) != set(expected):
        raise ValueError(f"Missing conditions in {path}")
    result = []
    for (line, target, n), group in sorted(groups.items()):
        if sorted(r["repeat"] for r in group) != list(range(ev["repeats"])):
            raise ValueError(f"Missing or duplicate rounds in {path}")
        result.append(
            dict(
                split=case[0],
                case=case,
                method=method,
                seed=seed,
                line=line,
                condition=target,
                cells=n,
                **summarize_rounds(group),
            )
        )
    return rows, result


def primary_interval(conditions, cfg, lines):
    """Only the held-out targets at the full population size determine the decision."""
    ev = cfg["evaluation"]
    selected = [r for r in conditions if r["split"] == "B" and r["cells"] == cfg["cells"]]
    valid = [r for r in selected if r["R"] is not None]
    info = {
        "split": "B",
        "cells": cfg["cells"],
        "metric": "R",
        "excluded": sorted((r["condition"], r["line"]) for r in selected if r["R"] is None),
    }
    missing = sorted(set(lines) - {r["line"] for r in valid})
    if missing:
        # The equal-weight mean over all cell lines is not estimable.
        info.update(
            lines=lines,
            missing_lines=missing,
            n_targets=len({r["condition"] for r in valid}),
            n_conditions=len(valid),
            estimate=None,
            ci=None,
            supported=None,
        )
        return info, np.empty(0)
    result = target_bootstrap(valid, "R", lines, ev["bootstrap"], ev["seed"])
    values = result.pop("bootstrap")
    info.update(result, supported=bool(result["ci"][0] > 0))
    return info, values


def summarize_seeds(seeds, cfg, lines):
    """Retain raw distances for exclusions, but use complete seed sets in both averages."""
    keys = ["split", "method", "cells"]
    condition_keys = keys + ["line", "condition"]
    groups = defaultdict(list)
    for row in seeds:
        groups[tuple(row[k] for k in condition_keys)].append(row)
    conditions = group_average(seeds, condition_keys, FIELDS)
    eligible = []
    for row in conditions:
        group = groups[tuple(row[k] for k in condition_keys)]
        if sorted(r["seed"] for r in group) != sorted(cfg["seeds"]):
            raise ValueError(f"Missing or duplicate seeds for {row}")
        if any(r["R"] is None for r in group):
            row["R"] = None
        # Preserve the line and population size even when no condition is eligible.
        eligible.append(row if row["R"] is not None else {**row, **dict.fromkeys(FIELDS)})
    by_line = group_average(eligible, keys + ["line"], FIELDS)
    overall = group_average(by_line, keys, FIELDS)
    for row in overall:
        covered = {
            r["line"] for r in by_line if r["R"] is not None and all(r[k] == row[k] for k in keys)
        }
        if covered != set(lines):
            row.update(dict.fromkeys(FIELDS))
    return conditions, by_line, overall


def latent_report(cfg, root, dest, manifest):
    if cfg["methods"] != ["pop"]:
        raise ValueError("EXP_001 evaluates only the Pop-FM encoder")
    lines = sorted(entry["name"] for entry in manifest["datasets"])
    rounds, seeds = [], []
    for job in itertools.product(cfg["cases"], cfg["seeds"], cfg["methods"]):
        rows, estimates = read_job(cfg, root / job_id(job), job, manifest)
        rounds.extend(rows)
        seeds.extend(estimates)
    conditions, by_line, overall = summarize_seeds(seeds, cfg, lines)
    primary, values = primary_interval(conditions, cfg, lines)
    with (dest / "undefined.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["split", "case", "line", "condition", "cells", "seed", "W", "reason"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in seeds:
            if row["R"] is None:
                writer.writerow(dict(row, reason="Mean W is zero"))
    for name, rows in [
        ("draws", rounds),
        ("seeds", seeds),
        ("conditions", conditions),
        ("cell_lines", by_line),
        ("overall", overall),
    ]:
        write_csv(dest / f"{name}.csv", rows)
    np.save(dest / "bootstrap.npy", values)
    atomic_json_save(
        {"primary": primary, "overall": overall, "records": len(rounds)}, dest / "summary.json"
    )
