"""Descriptive comparisons after both series have independently passed verification.

No model selection and no extra hypothesis tests. Average individual draws within
each condition, then use equal line weights, as in the registered reports.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KEY = ("case", "seed", "line", "condition", "repeat")


def rows(folder, filename):
    with (folder / "summary" / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(folder):
    """Use only knockdowns, including when reading pre-change reports."""
    entries = [
        r for r in rows(folder, "draws.csv") if r.get("control", "False") == "False"
    ]
    result = {tuple(row[k] for k in KEY): row for row in entries}
    if not entries or len(result) != len(entries):
        raise ValueError(f"Missing or non-unique draws in {folder}")
    return result


def decomposition(full, centered, alternate):
    """The mean shift is computed for each individual draw before averaging."""
    if full.keys() != centered.keys() or full.keys() != alternate.keys():
        raise ValueError("Draw sets differ")
    conditions = defaultdict(list)
    for key, record in full.items():
        for field in ("draw_hash", "noise_hash"):
            if (
                record[field] != centered[key][field]
                or record[field] != alternate[key][field]
            ):
                raise ValueError(f"Different cells or noise for {key}")
        a = float(record["generated_holdout_sw2"])
        b = float(centered[key]["pop_centered_sw2"])
        c = float(alternate[key]["pop_centered_sw2"])
        if (
            min(a, b, c) < 0
            or not np.isfinite([a, b, c]).all()
            or abs(b - c) > 1e-4
            or a + 1e-5 < b
        ):
            raise ValueError(f"Incompatible distances for {key}")
        mean2 = max(0, a * a - b * b)
        conditions[key[2:4]].append(
            [a, b, np.sqrt(mean2), mean2, b * b, a * a, abs(b - c)]
        )
    by_line = defaultdict(list)
    for (line, _), v in conditions.items():
        by_line[line].append(np.mean(v, axis=0))
    results = {k: np.mean(v, axis=0) for k, v in by_line.items()}
    results["overall"] = np.mean(list(results.values()), axis=0)
    for line, (d, c, m, m2, c2, d2, gap) in results.items():
        yield {
            "line": line,
            "full_sw2": d,
            "centered_sw2": c,
            "projected_mean": m,
            "mean_square": m2,
            "centered_square": c2,
            "full_square": d2,
            "mean_share": m2 / d2,
            "mean_abs_centered_gap": gap,
        }


def center_usage(monitor):
    """Distinguish hard individual assignments from concentration across cells."""
    w = np.asarray(monitor["center_weights"], dtype=np.float64)
    cell = float(monitor["effective_centers"])
    if (
        w.ndim != 1
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1.0, atol=1e-6)
        or not 1 - 1e-6 <= cell <= w.size + 1e-6
    ):
        raise ValueError("Invalid validation center statistics")
    w = w / w.sum()  # Correct accumulation error in the saved FP32 averages.
    return {
        "cell_effective": cell,
        "pooled_effective": float(1 / (w @ w)),
        "largest_center_1based": int(w.argmax()) + 1,
        "largest_weight": float(w.max()),
    }


def center_table(folder):
    """Read only existing validation logs. Pool within a model, never across fits."""
    for record in json.loads((folder / "summary/training.json").read_text()):
        case, seed, method = record["job"]
        if method != "pop":
            raise ValueError("Expected a Pop-FM validation record")
        fit = record["fit"]
        best = fit["best"]["epoch"]
        history = json.loads(
            (folder / "runs" / f"{case}_pop_{seed}/history.json").read_text()
        )
        if (
            history[best - 1]["epoch"] != best
            or history[best - 1]["monitor"] != fit["best_monitor"]
        ):
            raise ValueError(f"Validation record mismatch for {case}, {seed}")
        first = center_usage(history[0]["monitor"])
        yield {
            "case": case,
            "seed": seed,
            "best_epoch": best,
            "first_largest_weight": first["largest_weight"],
            **center_usage(fit["best_monitor"]),
        }


def reference_check(old, new):
    """Check that every sampled C used the same positions within the held-out pools."""
    count, gap = 0, 0.0
    with np.load(old) as a, np.load(new) as b:
        if not a.files or set(a.files) != set(b.files):
            raise ValueError("Different reference groups")
        for name in a.files:
            if not name.endswith("_positions"):
                continue
            pos = a[name]
            if not np.array_equal(pos, b[name]):
                raise ValueError(f"Different reference cells for {name}")
            metric = name.removesuffix("_positions") + "_sw2"
            x, y = a[metric], b[metric]
            if (
                x.shape != y.shape
                or x.shape != pos.shape[:-1]
                or not np.isfinite(x - y).all()
            ):
                raise ValueError(f"Inconsistent reference distances for {name}")
            gap = max(gap, float(np.abs(x - y).max()))
            count += pos.shape[0] * pos.shape[1]
    if not count:
        raise ValueError("Missing reference draws")
    return {"job": new.parent.name, "reference_draws": count, "max_abs_sw2_gap": gap}


def score_check(left, right):
    """Repeated Pop-FM scoring may differ slightly on different GPUs."""
    if left.keys() != right.keys() or not left:
        raise ValueError("Different paired scores")
    for key, a in left.items():
        if any(a[k] != right[key][k] for k in ("draw_hash", "noise_hash")):
            raise ValueError(f"Different repeated samples for {key}")
    for metric in ("centered_sw2", "variance_mae", "zero_mae", "corr_rmse"):
        field = "pop_" + metric
        diffs = []
        for key, a in left.items():
            x, y = a[field], right[key][field]
            if x == y == "":
                continue
            diffs.append(abs(float(x) - float(y)))
        if not diffs or not np.isfinite(diffs).all():
            raise ValueError(f"Missing or invalid repeated {metric}")
        yield {
            "metric": metric,
            "draws": len(diffs),
            "nonzero_differences": int(np.count_nonzero(diffs)),
            "mean_abs_gap": float(np.mean(diffs)),
            "max_abs_gap": max(diffs),
        }


def save(directory, name, table):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(table[0]))
        out.writeheader()
        out.writerows(table)


def compare(root):
    def folder(i):
        return root / f"exp_{i:03}"

    for i in range(1, 5):
        a, b = folder(i), folder(i + 4)
        if (a / "data/manifest.json").read_bytes() != (
            b / "data/manifest.json"
        ).read_bytes():
            raise ValueError("Data manifest changed")
        report = []

        def add(metric, old, new, report=report):
            old, new = float(old), float(new)
            report.append(
                {
                    "metric": metric,
                    "original": old,
                    "revised": new,
                    "revised_minus_original": new - old,
                }
            )

        if i == 1:
            save(b / "analysis", "center_usage.csv", list(center_table(b)))
            left, right = (rows(p, "overall.csv") for p in (a, b))
            for x, y in zip(left, right, strict=True):
                if x["cells"] != y["cells"] or x["chance"] != y["chance"]:
                    raise ValueError("Different retrieval setup")
                add(f"recall_at_1_{x['cells']}", x["recall_at_1"], y["recall_at_1"])
        elif i == 2:
            left, right = (rows(p, "overall.csv")[0] for p in (a, b))
            for key in ("input", "holdout", "t_model", "tau"):
                add(key, left[key], right[key])
            before, after = (indexed(p) for p in (a, b))
            if before.keys() != after.keys() or any(
                before[k][f] != after[k][f]
                for k in before
                for f in ("draw_hash", "noise_hash")
            ):
                raise ValueError("Different cross-series samples or noise")
            files = sorted((b / "runs").glob("B*_pop_*/references.npz"))
            if len(files) != len({k[:2] for k in after}):
                raise ValueError("Missing reference files")
            table = [
                reference_check(a / "runs" / p.parent.name / p.name, p) for p in files
            ]
            save(b / "analysis", "reference_checks.csv", table)
            detail = []
            for version, start, x in [(1, 3, before), (2, 7, after)]:
                for r in decomposition(
                    x, indexed(folder(start)), indexed(folder(start + 1))
                ):
                    detail.append({"version": version, **r})
            save(b / "analysis", "sw2_components.csv", detail)
        else:
            if i == 4:
                inputs = [indexed(folder(k)) for k in (7, 8)]
                save(b / "analysis", "repeated_scores.csv", list(score_check(*inputs)))
            left, right = (rows(p, "intervals.csv") for p in (a, b))
            for x, y in zip(left, right, strict=True):
                if x["metric"] != y["metric"]:
                    raise ValueError("Different comparison metric")
                for key in ("pop", "baseline", "delta"):
                    add(f"{key}_{x['metric']}", x[key], y[key])
        save(b / "analysis", "versions.csv", report)
        print(f"{b}: compared {len(report)} summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    compare(parser.parse_args().root)
