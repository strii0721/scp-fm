"""One target-disjoint Pop-FM train/test split with internal validation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.sampling.pop_sampling import draw_pairs
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.preprocess.pop_fm.pop_splits import sizes, stratify


def target_groups(counts, spec):
    """Hold out targets globally before sampling validation targets from the rest."""
    control = spec["control_label"]

    def eligible(minimum):
        return {
            str(t)
            for table in counts
            for t, n in table.items()
            if t != control and n >= minimum
        }

    test = eligible(spec["target_min_cells"])
    training = sorted(eligible(spec["train_min_cells"]) - test)
    random.Random(spec["split_seed"]).shuffle(training)
    k = int(len(training) * spec["validation_fraction"])
    groups = {"fit": training[k:], "validation": training[:k], "test": sorted(test)}
    if {role: len(names) for role, names in groups.items()} != spec["expected_targets"]:
        raise ValueError("Unexpected number of targets in train/test split")
    return groups


def control_rows(labels, batches, spec, line):
    """Recover the exact stratified NTC cells without reading an experiment directory.

    The original sampler used one RNG per line. Advance that stream for earlier
    eligible labels only. No earlier assignments are kept or used as test pools.
    """
    rng = np.random.default_rng([spec["split_seed"], line])
    for name, rows in grouped_rows(labels, np.ones(len(labels), dtype=bool)).items():
        n = len(rows)
        if name == spec["control_label"]:
            blocks = stratify(batches[rows], sizes(n, spec["control_strata"]), rng)
            return rows[blocks == 0], rows[blocks == 1]
        if n >= spec["target_min_cells"]:
            stratify(batches[rows], [n // 2, n - n // 2], rng)
    raise ValueError("Missing non-targeting controls")


def masks(labels, batches, groups, spec, line):
    """Each of the two training roles includes only conditions with enough cells."""
    names, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)

    def selected(role, threshold):
        return (np.isin(names, groups[role]) & (counts >= threshold))[inverse]

    fit = selected("fit", spec["train_min_cells"])
    validation = selected("validation", spec["train_min_cells"])
    test = selected("test", spec["target_min_cells"])
    fit_ids, val_ids = control_rows(labels, batches, spec, line)
    fit[fit_ids] = True
    validation[val_ids] = True
    return fit, validation, test


def grouped_rows(labels, mask):
    """Map condition names to sorted original matrix row IDs."""
    rows = np.flatnonzero(mask)
    rows = rows[np.argsort(labels[rows], kind="stable")]
    names, start, counts = np.unique(
        labels[rows], return_index=True, return_counts=True
    )
    return {str(t): rows[i : i + n] for t, i, n in zip(names, start, counts)}


def make_draws(test, cfg, line):
    """Share test draws across both evaluations and all model seeds."""
    ev = cfg["evaluation"]
    return np.stack(
        [
            draw_pairs(
                test[t],
                cfg["cells"],
                ev["rounds"],
                seed=ev["seed"],
                line=line,
                condition=j,
            )
            for j, t in enumerate(sorted(test))
        ]
    )


@dataclass(frozen=True)
class PopulationData:
    """Indices into the raw-row-ordered expression matrix for a single cell line."""

    fit: dict[str, np.ndarray]
    validation: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    draws: dict[str, np.ndarray]
    statistics: dict[str, np.ndarray]

    @classmethod
    def load(cls, root: Path, entry: dict):
        """Read one line. draws[target] has axes X/Y, round, cell."""
        name = entry["name"]
        for path, expected in entry["files"].items():
            if checksum(root / path) != expected:
                raise ValueError(f"Invalid dataset file: {path}")
        directory = root / "data" / name
        with np.load(directory / "rows.npz") as values:
            labels, train, test = values["labels"], values["train"], values["test"]
            if train.dtype != bool or test.dtype != bool or (train & test).any():
                raise ValueError(f"Invalid train/test flags in {name}")
        with np.load(directory / "train.npz") as values:
            fit, val = values["fit"], values["validation"]
            if not np.array_equal(np.sort(np.r_[fit, val]), np.flatnonzero(train)):
                raise ValueError(f"Invalid internal training split in {name}")
        internal = np.zeros(len(labels), dtype=bool)
        internal[val] = True
        testing = grouped_rows(labels, test)
        with np.load(root / "sampling" / f"{name}.npz") as values:
            if values["conditions"].tolist() != sorted(testing):
                raise ValueError(f"Test conditions differ in {name}")
            pairs = dict(zip(sorted(testing), values["pairs"], strict=True))
        with np.load(directory / "statistics.npz") as values:
            statistics = dict(values)
        statistics["mmd_bandwidths"] = np.asarray(entry["mmd_bandwidths"])
        return cls(
            grouped_rows(labels, train & ~internal),
            grouped_rows(labels, internal),
            testing,
            pairs,
            statistics,
        )
