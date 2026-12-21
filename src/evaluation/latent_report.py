"""Summaries for EXP_003. Sampling rounds, seeds and target genes are different units."""

from __future__ import annotations

import csv
import itertools
import json
from collections import defaultdict

import numpy as np

from src.cli.eval_pop_fm import write_csv
from src.cli.run_pop_fm_val import job_id
from src.evaluation.pop_fm_eval import group_average
from src.utils.io import atomic_json_save

FIELDS = (
    "within",
    "within_p025",
    "within_p975",
    "control_within",
    "W",
    "D",
    "difference",
    "D_gt_W",
    "R",
    "order_max_abs",
)


def summarize_rounds(rows):
    """Compute ratios of means. Negative differences are retained, undefined ratios left blank."""

    def mean(key):
        return float(np.mean([row[key] for row in rows]))

    low, high = np.quantile([r["within"] for r in rows], [0.025, 0.975])
    out = {"within": mean("within"), "within_p025": float(low), "within_p975": float(high)}
    if "W" in rows[0]:
        out.update({k: mean(k) for k in ("control_within", "W", "D", "difference", "D_gt_W")})
        out["R"] = out["difference"] / out["W"] if out["W"] else None
    if "order_max_abs" in rows[0]:
        out["order_max_abs"] = max(row["order_max_abs"] for row in rows)
    return {k: out.get(k) for k in FIELDS}


def primary_interval(conditions, cfg):
    """Resample whole target genes and retain method pairs and equal cell-line weights."""
    methods = cfg["methods"]
    matched = defaultdict(dict)
    for r in conditions:
        if r["split"] == "B" and not r["control"] and r["cells"] == cfg["cells"]:
            matched[r["condition"], r["line"]][r["method"]] = r["R"]
    lines = sorted({line for _, line in matched})
    if not lines or any(set(m) != set(methods) for m in matched.values()):
        raise ValueError("Missing matched held-out conditions")
    excluded = sorted(k for k, scores in matched.items() if None in scores.values())
    valid = sorted(matched.keys() - set(excluded))
    targets = sorted({t for t, _ in valid})
    info = {
        "lines": lines,
        "n_targets": len(targets),
        "n_conditions": len(valid),
        "excluded": excluded,
        "order": [*methods, "pop_minus_nonlinear"],
    }
    if {line for _, line in valid} != set(lines):
        return dict(**info, estimate=None, ci=None), np.empty((0, len(methods) + 1))
    x = np.full((len(targets), len(lines), len(methods)), np.nan)
    for t, line in valid:
        x[targets.index(t), lines.index(line)] = [matched[t, line][m] for m in methods]

    def statistic(sample):
        means = np.nanmean(sample, axis=0).mean(axis=0)
        diff = means[methods.index("pop")] - means[methods.index("nonlinear")]
        return [*means.tolist(), float(diff)]

    ev = cfg["evaluation"]
    rng = np.random.default_rng(ev["seed"])
    values, rejected = [], 0
    while len(values) < ev["bootstrap"]:
        sample = x[rng.integers(len(x), size=len(x))]
        if np.isnan(sample[:, :, 0]).all(axis=0).any():
            rejected += 1
            continue
        values.append(statistic(sample))
    intervals = np.quantile(values, [0.025, 0.975], axis=0).T.tolist()
    return dict(
        **info, estimate=statistic(x), ci=intervals, resampled_empty_lines=rejected
    ), np.asarray(values)


def read_job(cfg, path, job, manifest):
    case, seed, method = job
    ev = cfg["evaluation"]
    expected = {
        (entry["name"], target, n): f"line{li}_condition{j}"
        for li, entry in enumerate(manifest["datasets"])
        for j, target in enumerate(sorted(entry["reports"][case]["candidates"]))
        for n in ev["sizes"]
    }
    rows = json.loads((path / "scores.json").read_text())
    groups = defaultdict(list)
    for row in rows:
        key = row["line"], row["condition"], row["cells"]
        control = row["condition"] == cfg["preprocess"]["control_label"]
        if expected.get(key) != row["sample_key"] or control != row["control"]:
            raise ValueError(f"Unexpected sample {key}")
        required = ["within"]
        if not control:
            required += ["W", "D", "control_within", "D_gt_W", "difference"]
        if row["cells"] == cfg["cells"]:
            required.append("order_max_abs")
        if not np.isfinite([row[k] for k in required]).all():
            raise ValueError(f"Non-finite scores for {key}")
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
                control=group[0]["control"],
                cells=n,
                **summarize_rounds(group),
            )
        )
    return rows, result


def aggregate(rows, keys):
    """Average distance statistics but keep the worst row-order error in each group."""
    grouped = group_average(rows, keys, FIELDS)
    maxima = defaultdict(float)
    for row in rows:
        if row["order_max_abs"] is not None:
            key = tuple(row[k] for k in keys)
            maxima[key] = max(maxima[key], row["order_max_abs"])
    for row in grouped:
        row["order_max_abs"] = maxima.get(tuple(row[k] for k in keys))
    return grouped


def latent_report(cfg, root, dest, manifest):
    rounds, seeds = [], []
    for job in itertools.product(cfg["cases"], cfg["seeds"], cfg["methods"]):
        rows, estimates = read_job(cfg, root / job_id(job), job, manifest)
        rounds.extend(rows)
        seeds.extend(estimates)
    keys = ["split", "method", "cells", "control"]
    condition_keys = keys + ["line", "condition"]
    conditions = aggregate(seeds, condition_keys)
    # A condition with any undefined R must not be averaged over the remaining seeds.
    missing = set()
    undefined = []
    for row in seeds:
        if row["W"] == 0:
            missing.add(tuple(row[k] for k in condition_keys))
            undefined.append(
                {k: row[k] for k in condition_keys + ["case", "seed"]}
                | {"ratio": "R", "denominator": "W"}
            )
    for row in conditions:
        if tuple(row[k] for k in condition_keys) in missing:
            row["R"] = None
    by_line = aggregate(conditions, keys + ["line"])
    overall = aggregate(by_line, keys)
    primary, values = primary_interval(conditions, cfg)
    with (dest / "undefined.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=keys + ["line", "condition", "case", "seed", "ratio", "denominator"]
        )
        writer.writeheader()
        writer.writerows(undefined)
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
