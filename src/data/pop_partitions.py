"""Whole-condition train/test folds with stable raw matrix row numbers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.pop_sampling import draw_pairs
from src.preprocess.pop_fm_preprocess import checksum
from src.preprocess.pop_splits import TRAIN, partition


def masks(labels, batches, mapping, spec, line_index):
    """Each target is excluded from training on its own fold, even below the test cutoff."""
    names, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    control = names == spec["control_label"]
    folds = np.array([mapping[t] if not c else -1 for t, c in zip(names, control)])
    held = np.arange(spec["folds"])[:, None] == folds
    train = ((~held) & (~control) & (counts >= spec["train_min_cells"]))[:, inverse]
    test = (held & (counts >= spec["target_min_cells"]))[:, inverse]
    if control.any():
        # Replay the original stratified control draw. The historical RNG advanced
        # with each preceding label, so drawing controls in isolation changes IDs.
        if spec["control_training"] != "original":
            raise ValueError("Unknown training control selection")
        rows = control[inverse]
        original = partition(labels, batches, mapping, spec, line_index)
        train[:, rows] = original[0, rows] == TRAIN
    return train, test


def grouped_rows(labels, mask):
    """Map condition names to sorted original row IDs, without renumbering cells."""
    rows = np.flatnonzero(mask)
    rows = rows[np.argsort(labels[rows], kind="stable")]
    names, start, counts = np.unique(
        labels[rows], return_index=True, return_counts=True
    )
    return {str(t): rows[i : i + n] for t, i, n in zip(names, start, counts)}


def test_draws(test, cfg, fold, line):
    """One shared sequence of full-condition permutations, independent of model seed."""
    ev = cfg["evaluation"]
    return np.stack(
        [
            draw_pairs(
                test[t],
                cfg["cells"],
                ev["rounds"],
                seed=ev["seed"],
                fold=fold,
                line=line,
                condition=j,
            )
            for j, t in enumerate(sorted(test))
        ]
    )


@dataclass(frozen=True)
class PopulationFold:
    """IDs index the immutable expression matrix, including cells unused in this fold."""

    train: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    draws: dict[str, np.ndarray]
    statistics: dict[str, np.ndarray]

    @classmethod
    def load(cls, root: Path, manifest: dict, case: str, line: str):
        """Read a single cell line and fold. draws[target] has axes X/Y, round, cell."""
        record = next(entry for entry in manifest["datasets"] if entry["name"] == line)
        fold = manifest["cases"].index(case)
        report = record["reports"][case]
        directory = root / "data" / line
        rows = directory / "rows.npz"
        stats = directory / f"{case}.npz"
        draws = root / "sampling" / line / f"{case}.npz"
        for path, expected in (
            (rows, record["row_hash"]),
            (stats, report["statistics_sha256"]),
            (draws, report["draws_sha256"]),
        ):
            if checksum(path) != expected:
                raise ValueError(f"Invalid dataset file: {path}")
        with np.load(rows) as values:
            labels = values["labels"]
            train = grouped_rows(labels, values["train"][fold])
            test = grouped_rows(labels, values["test"][fold])
        with np.load(draws) as values:
            if values["conditions"].tolist() != sorted(test):
                raise ValueError(f"Test conditions differ in {draws}")
            pairs = dict(zip(sorted(test), values["pairs"], strict=True))
        with np.load(stats) as values:
            statistics = dict(values)
        statistics["mmd_bandwidths"] = np.asarray(report["mmd_bandwidths"])
        return cls(train, test, pairs, statistics)
