"""Pair each Pop-FM probe with the same pseudobulk draw in EXP_014."""

from collections import defaultdict
from math import isfinite
from pathlib import Path

from src.evaluation.correlation_probe import IDENTITY
from src.evaluation.pop_stats import group_average


def _pair(pop, pb):
    row = {k: pop[k] for k in IDENTITY}
    for target in ("x", "y"):
        valid = f"valid_{target}"
        count = pop[valid]
        if count != pb[valid] or count < 0:
            raise ValueError(f"Inconsistent {valid} for {row}")
        field = f"e_{target}"
        a, b = pop[field], pb[field]
        for error in (a, b):
            if (error is None) != (count == 0) or (
                error is not None and not isfinite(error)
            ):
                raise ValueError(f"Invalid {field} for {row}")
        row[valid] = count
        row[f"{field}_pop"] = a
        row[f"{field}_pb"] = b
        row[f"delta_{target}"] = b - a if count else None
    return row


def write_pairs(rows, sources, dest: Path) -> list[dict]:
    """Positive differences indicate lower error using Pop-FM for the same draw."""
    from src.cli.eval_pop_fm import write_csv

    sources = sorted(sources)
    expected = {*sources, "pseudobulk"}
    if not sources or len(expected) != len(sources) + 1:
        raise ValueError("Expected distinct Pop-FM sources excluding pseudobulk")
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in IDENTITY if k != "source")
        source = row["source"]
        if source in groups[key]:
            raise ValueError(f"Duplicate probe draw for {source} at {key}")
        groups[key][source] = row
    if not groups:
        raise ValueError("No probe draws")
    for key, group in groups.items():
        if group.keys() != expected:
            raise ValueError(f"Unmatched sources at {key}: {group.keys() ^ expected}")

    ordered = sorted(groups.items())
    draws = [
        _pair(group[source], group["pseudobulk"])
        for source in sources
        for _, group in ordered
    ]
    # Apply the same weighting as correlation_probe.summarize, pooling folds
    # within a cell line and allowing X and Y to omit distinct empty targets.
    metrics = draws
    for keys in (
        ["source", "case", "line", "condition", "seed"],
        ["source", "case", "line", "condition"],
        ["source", "line"],
        ["source"],
    ):
        metrics = group_average(metrics, keys, ("delta_x", "delta_y"))

    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "paired_draws.csv", draws)
    write_csv(dest / "paired_metrics.csv", metrics)
    return metrics
