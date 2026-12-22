"""Evaluate frozen reconstructions and matched comparisons of population encoders."""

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

SLICED_METRICS = ("sw2", "centered_sw2")
MARGINAL_METRICS = ("variance_mae", "zero_mae")
GENE_METRICS = (*MARGINAL_METRICS, "corr_rmse")
TRAIN_STATS_METRICS = (*SLICED_METRICS, "corr_rmse")
ERRORS = ("centered_sw2", *GENE_METRICS)
# Training diagnostics remain separate from the reconstruction endpoint.
DISTANCES = ("generated_input_sw2", "generated_holdout_sw2", "observed_sw2")
METRIC_FIELDS = {
    m: (f"generated_holdout_{m}",)
    for m in ("w2", "centered_w2", "mmd2", *SLICED_METRICS, "mean_l2", *GENE_METRICS)
}
SCORE_FIELDS = tuple(field for columns in METRIC_FIELDS.values() for field in columns)
FIELDS = tuple(
    f"{prefix}_{metric}" for metric in ERRORS for prefix in ("pop", "baseline", "delta")
)


def select_metrics(metrics=None):
    """Validate requested reconstruction metrics and keep the report column order."""
    if metrics is None:
        return tuple(METRIC_FIELDS)
    names = (metrics,) if isinstance(metrics, str) else tuple(metrics)
    unknown = [m for m in names if m not in METRIC_FIELDS]
    if unknown:
        raise ValueError(f"Unknown reconstruction metrics: {unknown}")
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose at least one metric without duplicates")
    return tuple(m for m in METRIC_FIELDS if m in names)


def evaluation_stats(line, names):
    """Load only the training summaries required by the requested metrics."""
    stats = {}
    if any(m in names for m in TRAIN_STATS_METRICS):
        with np.load(line.stats_path) as saved:
            stats.update(saved)
    if "mmd2" in names:
        stats["mmd_bandwidths"] = line.mmd_bandwidths
    return stats


def project(cells, stats):
    pcs = (cells - stats["mean"]) @ stats["components"].T
    return pcs.astype(np.float64) @ stats["directions"]


def projections(cells, stats):
    """Sorted projections along fixed directions in the train-only PCA space."""
    if cells.ndim != 3 or cells.shape[1] < 2 or not np.isfinite(cells).all():
        raise ValueError("Expected batches of at least two finite expression vectors")
    return np.sort(project(cells, stats), axis=1)


def features(cells, stats, *, metrics=ERRORS, selected_only=False):
    """Use all genes for marginal errors; only paired legacy runs restrict them."""
    result = {}
    if any(m in metrics for m in SLICED_METRICS):
        result["projections"] = projections(cells, stats)
    if not any(m in metrics for m in GENE_METRICS):
        return result
    if cells.ndim != 3 or cells.shape[1] < 2 or cells.shape[2] == 0:
        raise ValueError("Expected populations with at least two cells and one gene")
    if any(m in metrics for m in MARGINAL_METRICS):
        x = cells[..., stats["selected"]] if selected_only else cells
        if "variance_mae" in metrics:
            result["variance"] = np.var(x, axis=1, dtype=np.float64, ddof=1)
        if "zero_mae" in metrics:
            result["zero"] = np.mean(x == 0, axis=1)
    if "corr_rmse" in metrics:
        x = cells[..., stats["selected"]].astype(np.float64)
        centered = x - x.mean(axis=1, keepdims=True)
        squared = np.sum(centered**2, axis=1)
        valid = np.ptp(x, axis=1) > 0
        unit = centered / np.sqrt(np.where(valid, squared, 1.0))[:, None, :]
        # A constant generated gene has correlation zero with every other gene.
        unit *= valid[:, None, :]
        correlation = unit.transpose(0, 2, 1) @ unit
        i, j = np.triu_indices(x.shape[-1], k=1)
        result["corr"] = correlation[:, i, j]
        result["pairs"] = valid[:, i] & valid[:, j]
    return result


def rms(delta):
    return np.sqrt(np.mean(delta**2, axis=(1, 2)))


def compare(generated, reference, *, metrics=ERRORS):
    """The real sample determines the valid gene pairs for this comparison."""
    result = {}
    if any(m in metrics for m in SLICED_METRICS):
        delta = generated["projections"] - reference["projections"]
        if "sw2" in metrics:
            result["sw2"] = rms(delta)
        if "centered_sw2" in metrics:
            # Per-direction shifts commute with sorting, so center after projection.
            result["centered_sw2"] = rms(delta - delta.mean(axis=1, keepdims=True))
    for key in ("variance", "zero"):
        metric = f"{key}_mae"
        if metric in metrics:
            result[metric] = np.abs(generated[key] - reference[key]).mean(axis=1)
    if "corr_rmse" in metrics:
        mask = reference["pairs"]
        n = mask.sum(axis=1)
        ss = (((generated["corr"] - reference["corr"]) ** 2) * mask).sum(axis=1)
        result["corr_rmse"] = np.sqrt(
            np.divide(ss, n, out=np.full_like(ss, np.nan), where=n > 0)
        )
    return result


def score_row(scores, index):
    """Serialize a draw. Only correlations without eligible gene pairs may be missing."""
    row = {}
    for field, values in scores.items():
        value = float(values[index])
        if np.isnan(value) and field in ("corr_rmse", *METRIC_FIELDS["corr_rmse"]):
            value = None
        elif not np.isfinite(value) or (
            value < 0 and field not in ("mmd2", *METRIC_FIELDS["mmd2"])
        ):
            raise FloatingPointError(f"Invalid {field} at draw {index}")
        row[field] = value
    return row


class ReconstructionEvaluator:
    """Compare generated cells to the independent sample Y for every reconstruction metric."""

    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def score(generated, x=None, y=None, stats=None, *, metrics=None):
        """Score generated populations against Y, with shape [round, cell, gene].

        The optional x preserves the previous positional API. Its values are never
        used for scoring. Only Y defines the eligible pairs for correlation.
        """
        from src.evaluation.pop_w2 import full_w2, mean_distances

        names = select_metrics(metrics)
        if y is None or generated.ndim != 3 or generated.shape != y.shape:
            raise ValueError("Expected matched generated and Y populations")
        if x is not None and x.shape != generated.shape:
            raise ValueError("Expected aligned input and generated populations")
        values = {}
        if any(m in names for m in (*SLICED_METRICS, *GENE_METRICS)):
            if stats is None and any(m in names for m in TRAIN_STATS_METRICS):
                raise ValueError("Expected training statistics for selected metrics")
            pred = features(generated, stats, metrics=names)
            target = features(y, stats, metrics=names)
            values.update(compare(pred, target, metrics=names))
        if "mmd2" in names:
            from src.evaluation.pop_mmd import get_bandwidths, mmd2

            values["mmd2"] = mmd2(generated, y, get_bandwidths(stats))
        if "w2" in names or "centered_w2" in names:
            values["w2"] = full_w2(generated, y)
        if "mean_l2" in names or "centered_w2" in names:
            values.update(
                mean_distances(
                    generated,
                    y,
                    w2=values.get("w2") if "centered_w2" in names else None,
                )
            )
        return {METRIC_FIELDS[m][0]: values[m] for m in names}

    def reference_plan(self, expression, pools, ids, *, stream):
        """Draw and validate C once per replicate for all requested metrics."""
        from src.evaluation.pop_reference import reference_positions, validate_positions

        spec = self.cfg["evaluation"]["reference"]
        if spec["batch_size"] < 1 or not 0 < spec["quantile"] <= 1:
            raise ValueError("Invalid reference batch size or quantile")
        positions = reference_positions(pools, ids, spec["repeats"], stream)
        validate_positions(positions, pools, ids, spec["repeats"])
        if any((pool >= len(expression)).any() for pool in pools):
            raise ValueError("Sample pool outside expression matrix")
        return positions

    def references(
        self, expression, pools, ids, stats=None, *, stream, device="cpu", metrics=None
    ):
        """Score C against the same Y used to evaluate the generated sample."""
        from src.evaluation.pop_reference import reference_scores

        names = select_metrics(
            self.cfg["evaluation"].get("metrics") if metrics is None else metrics
        )
        positions = self.reference_plan(expression, pools, ids, stream=stream)
        batch_size = self.cfg["evaluation"]["reference"]["batch_size"]
        real = reference_scores(
            expression, pools, ids, positions, stats, device, batch_size, metrics=names
        )
        return positions, real

    def evaluate_condition(
        self,
        generated,
        expression,
        pools,
        ids,
        stats=None,
        *,
        stream,
        device="cpu",
        metrics=None,
    ):
        """Score one condition and seed from saved [round, cell, gene] predictions.

        The two disjoint pools and ids[2, round, cell] index rows of expression.
        stream is a sequence of integer seeds. These local bounds are for this
        condition only. For a multi-condition study use report(), never average bounds.
        """
        from src.evaluation.pop_reference import threshold
        from src.evaluation.reconstruction_report import round_means, unavailable

        spec = self.cfg["evaluation"]["reference"]
        if ids.ndim != 3 or generated.shape != (*ids.shape[1:], expression.shape[1]):
            raise ValueError(
                "Generated cells must match the recorded draws and gene dimension"
            )
        names = select_metrics(
            self.cfg["evaluation"].get("metrics") if metrics is None else metrics
        )
        _, real = self.references(
            expression, pools, ids, stats, stream=stream, device=device, metrics=names
        )
        scores = self.score(generated, y=expression[ids[1]], stats=stats, metrics=names)
        results = {}
        for metric in names:
            columns = METRIC_FIELDS[metric]
            model = np.column_stack([scores[c] for c in columns])
            means = round_means(metric, model, real[metric], spec["repeats"])
            results[metric] = (
                threshold(*means, spec["quantile"], metric=metric)
                if means is not None
                else unavailable(spec)
            )
        return results

    @torch.inference_mode()
    def evaluate(self, model, data, seed, dest, device, *, metrics=None):
        """Score a frozen model, storing matched draws for the final report."""
        model.eval()
        cfg = self.cfg
        ev = cfg["evaluation"]
        rows, draws, stats, references = [], {}, {}, {}
        absolute = ev["task"] == "reconstruction"
        if not absolute and metrics is not None:
            raise ValueError("Metric selection is only available for reconstruction")
        names = select_metrics(ev.get("metrics") if metrics is None else metrics)
        paired = "paired" in ev
        if paired:
            from src.evaluation.paired_reconstruction import (
                attach_reference,
                verify_pair,
            )

            if not absolute or names != tuple(METRIC_FIELDS):
                raise ValueError(
                    "Paired evaluation requires the complete registered metric set"
                )
            baseline = attach_reference(cfg, data, seed, dest)
        if absolute:
            from src.evaluation.pop_reference import validation_check

            if not paired and "mmd2" in names:
                from src.evaluation.pop_mmd import prepare_bandwidths

                prepare_bandwidths(data, cfg, dest)
            validation_check(data, cfg, device, dest, metrics=names)
        for index, line, label, key, ids in sampling_plan(data, cfg):
            if ids.shape != (2, ev["repeats"], data.cells) or key in draws:
                raise ValueError(f"Invalid draw plan: {key}")
            draws[key] = ids
            if line.name not in stats:
                stats[line.name] = evaluation_stats(line, names if absolute else ERRORS)
            axes = stats[line.name]
            if absolute and not paired:
                positions, real = self.references(
                    line.x,
                    line.test[label],
                    ids,
                    axes,
                    stream=[ev["seed"], seed, data.case_index, index, 83],
                    device=device,
                    metrics=names,
                )
                references[key + "_positions"] = positions
                for metric, values in real.items():
                    references[key + "_" + metric] = values
            # Independent of the method. Both models see the same noise at a given seed.
            rng = np.random.default_rng([ev["seed"], seed, data.case_index, index, 20])
            gate_rng = None
            if "gate_seed" in ev:
                gate_stream = [ev["gate_seed"], seed, data.case_index, index]
                gate_rng = np.random.default_rng(gate_stream)
            for start in range(0, ev["repeats"], ev["batch_size"]):
                section = slice(start, start + ev["batch_size"])
                x = line.x[ids[0, section]]
                z = rng.standard_normal(x.shape, dtype=np.float32)
                extra = {}
                if gate_rng is not None:
                    uniforms = gate_rng.random(x.shape, dtype=np.float32)
                    extra["gate_uniform"] = torch.from_numpy(uniforms).to(device)
                generated = (
                    model.reconstruct_from_population(
                        torch.from_numpy(x).to(device),
                        data.cells,
                        ev["ode_steps"],
                        ev["ode_method"],
                        noise=torch.from_numpy(z).to(device),
                        **extra,
                    )
                    .cpu()
                    .numpy()
                )
                y = line.x[ids[1, section]]
                if absolute:
                    errors = self.score(generated, y=y, stats=axes, metrics=names)
                else:
                    errors = compare(
                        features(generated, axes, selected_only=True),
                        features(y, axes, selected_only=True),
                    )
                for offset in range(len(x)):
                    r = start + offset
                    measures = score_row(errors, offset)
                    if gate_rng is not None:
                        measures["gate_stream"] = gate_stream
                        measures["gate_hash"] = hashlib.sha256(
                            uniforms[offset]
                        ).hexdigest()
                        measures["generated_hash"] = hashlib.sha256(
                            generated[offset].tobytes()
                        ).hexdigest()
                    rows.append(
                        {
                            "line": line.name,
                            "condition": label,
                            "repeat": r,
                            "sample_key": key,
                            "draw_hash": hashlib.sha256(
                                ids[:, r].tobytes()
                            ).hexdigest(),
                            "noise_hash": hashlib.sha256(z[offset]).hexdigest(),
                            **measures,
                        }
                    )
            print(
                f"{data.case} {line.name} {label}: {ev['repeats']} rounds scored",
                flush=True,
            )
        if paired:
            verify_pair(baseline, draws, rows)
        elif absolute:
            np.savez(dest / "references.npz", **references)
        np.savez_compressed(dest / "draws.npz", **draws)
        atomic_json_save(rows, dest / "scores.json")

    def report(self, root, dest, manifest, *, metrics=None):
        """Summarize complete runs, preserving the separate paired comparison protocol."""
        if self.cfg["evaluation"]["task"] == "comparison":
            if metrics is not None:
                raise ValueError(
                    "Metric selection is only available for reconstruction"
                )
            return comparison_report(self.cfg, root, dest, manifest=manifest)
        from src.evaluation.reconstruction_report import reconstruction_report

        return reconstruction_report(self.cfg, root, dest, manifest, metrics=metrics)


def evaluate(model, data, cfg, seed, dest, device):
    """Compatibility entry point for callers that pass the configuration directly."""
    return ReconstructionEvaluator(cfg).evaluate(model, data, seed, dest, device)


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
            if label != cfg["preprocess"]["control_label"]
            for r in range(cfg["evaluation"]["repeats"])
        }
        common = {}
        for seed in cfg["seeds"]:
            jobs = {}
            for method in cfg["methods"]:
                path = root / job_id((case, seed, method)) / "scores.json"
                scores = json.loads(path.read_text(encoding="utf-8"))
                for record in scores:
                    if record.get("control", False):
                        raise ValueError(f"Unexpected control in {path}")
                    for field in ERRORS:
                        value = record[field]
                        if field == "corr_rmse" and value is None:
                            continue
                        if value is None or not np.isfinite(value) or value < 0:
                            raise ValueError(f"Invalid {field} in {path}")
                by_draw = {(r["line"], r["condition"], r["repeat"]): r for r in scores}
                if len(by_draw) != len(scores) or set(by_draw) != expected:
                    raise ValueError(
                        f"Missing, unexpected or duplicate draws in {path}"
                    )
                jobs[method] = by_draw
            for key in sorted(expected):
                pop, ref = jobs["pop"][key], jobs[baseline][key]
                fields = ("sample_key", "draw_hash", "noise_hash")
                if any(pop[field] != ref[field] for field in fields):
                    raise ValueError(
                        f"Unpaired samples or noise: {case}, {seed}, {key}"
                    )
                missing = pop["corr_rmse"] is None
                if missing != (ref["corr_rmse"] is None):
                    raise ValueError(f"Unpaired correlation scores: {key}")
                identity = (pop["draw_hash"], missing)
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
        entry["conclusion"] = (
            "pop" if high < 0 else baseline if low > 0 else "inconclusive"
        )
        results[metric] = entry
    return results, samples


def comparison_report(cfg, root: Path, dest: Path, *, manifest):
    """Aggregate rounds, seeds, conditions and lines in the order specified in §5.1.5."""
    from src.cli.eval_pop_fm import write_csv

    rows = list(_paired_rows(cfg, root, manifest))
    keys = ["split"]
    by_seed = group_average(rows, keys + ["line", "condition", "case", "seed"], FIELDS)
    conditions = group_average(by_seed, keys + ["line", "condition"], FIELDS)
    by_line = group_average(conditions, keys + ["line"], FIELDS)
    overall = group_average(by_line, keys, FIELDS)
    # Missing all valid pairs throughout a cell line prevents a three-line average.
    for row in overall:
        if any(
            r["delta_corr_rmse"] is None and all(r[k] == row[k] for k in keys)
            for r in by_line
        ):
            for prefix in ("pop", "baseline", "delta"):
                row[prefix + "_corr_rmse"] = None

    lines = [entry["name"] for entry in manifest["datasets"]]
    paired, bootstrap = paired_intervals(
        [r for r in conditions if r["split"] == "B"],
        lines,
        cfg["evaluation"],
        cfg["methods"][1],
    )
    # The same Y is used across methods and seeds. Count each shared round once.
    skip_keys = ("split", "case", "line", "condition", "repeat")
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
    summary = {
        "decision_split": "B",
        "cells": cfg["cells"],
        "overall": overall,
        "baseline": cfg["methods"][1],
        "paired": paired,
        "records": len(rows),
        "skipped_corr_rounds": len(skipped),
    }
    atomic_json_save(summary, dest / "summary.json")
    return summary
