"""Build or verify the shared Pop-FM train/test tables, independently of model fitting."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from src.cli.preprocess import digest, exclusive, read_manifest
from src.data.pop_partitions import PopulationFold, grouped_rows, masks, test_draws
from src.evaluation.pop_mmd import fit_bandwidths
from src.preprocess.pop_fm_preprocess import (
    aligned_matrix,
    checksum,
    metadata,
    train_statistics,
)
from src.preprocess.pop_splits import assign_folds
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save


def settings(cfg):
    """Moving the matrix cache between nodes does not change the dataset."""
    spec = cfg["preprocess"]
    return {
        "schema": "pop-fm/train-test/1",
        "preprocess": {k: v for k, v in spec.items() if k != "output_root"},
        "evaluation": cfg["evaluation"],
        "cells": cfg["cells"],
    }


def build_line(root, cfg, line, li, genes, mapping, cases):
    spec, ev = cfg["preprocess"], cfg["evaluation"]
    labels, name = line["labels"], line["name"]
    train, test = masks(labels, line["batches"], mapping, spec, li)
    directory, sampling = root / "data" / name, root / "sampling" / name
    directory.mkdir(parents=True)
    sampling.mkdir(parents=True)
    rows = directory / "rows.npz"
    np.savez_compressed(
        rows,
        labels=labels,
        train=train,
        test=test,
        batches=line["batches"],
        barcodes=line["barcodes"],
    )
    x, meta = aligned_matrix(line, genes, spec, Path(spec["output_root"]))
    record = dict(
        meta,
        name=name,
        original_shape=list(line["shape"]),
        row_hash=checksum(rows),
        reports={},
    )
    for fold, case in enumerate(cases):
        stats, draws = directory / f"{case}.npz", sampling / f"{case}.npz"
        training = grouped_rows(labels, train[fold])
        testing = grouped_rows(labels, test[fold])
        pairs = test_draws(testing, cfg, fold, li)
        np.savez_compressed(draws, conditions=sorted(testing), pairs=pairs)
        train_ids = np.flatnonzero(train[fold])
        seed = spec["split_seed"] + 10 * li + fold
        explained = train_statistics(x, train_ids, spec, ev, seed, stats)
        bandwidths = fit_bandwidths(
            x, [train_ids], seed=[ev["seed"], fold, li], scales=ev["mmd_scales"]
        )
        ntc = training.get(spec["control_label"], ())
        record["reports"][case] = {
            "training_conditions": len(training)
            - int(spec["control_label"] in training),
            "training_cells": len(train_ids),
            "training_controls": len(ntc),
            "test_conditions": len(testing),
            "test_cells": int(test[fold].sum()),
            "explained": explained,
            "mmd_bandwidths": bandwidths.tolist(),
            "statistics_sha256": checksum(stats),
            "draws_sha256": checksum(draws),
        }
        print(
            f"{case} {name}: train={len(train_ids)} test={test[fold].sum()} "
            f"test_conditions={len(testing)}",
            flush=True,
        )
    return record


def write_tables(root, manifest, lines, control):
    """Record human-readable counts by fold, and condition membership for every line."""
    cases = manifest["cases"]
    with (root / "data/conditions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "line",
                "condition",
                "raw_cells",
                "held_out_fold",
                *[f"{case}_{k}" for case in cases for k in ("train", "test")],
            ]
        )
        for line in lines:
            with np.load(root / "data" / line["name"] / "rows.npz") as rows:
                labels, train, test = rows["labels"], rows["train"], rows["test"]
            names, inverse = np.unique(labels, return_inverse=True)
            counts = np.stack(
                [
                    np.bincount(inverse[mask], minlength=len(names))
                    for fold in zip(train, test)
                    for mask in fold
                ]
            )
            for j, name in enumerate(names):
                held = "" if name == control else manifest["target_fold"][name]
                writer.writerow(
                    [line["name"], name, line["counts"][name], held, *counts[:, j]]
                )
    fields = [
        "training_conditions",
        "training_cells",
        "training_controls",
        "test_conditions",
        "test_cells",
    ]
    with (root / "data/folds.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fold", *fields])
        for case in cases:
            writer.writerow(
                [
                    case,
                    *[
                        sum(d["reports"][case][f] for d in manifest["datasets"])
                        for f in fields
                    ],
                ]
            )
    return {
        name: checksum(root / "data" / name) for name in ("conditions.csv", "folds.csv")
    }


def build(root, cfg):
    spec = cfg["preprocess"]
    lines, genes, missing = metadata(cfg)
    cases = [f"B{i + 1}" for i in range(spec["folds"])]
    mapping, eligible = assign_folds([line["counts"] for line in lines], spec)
    if not np.array_equal(eligible, spec["expected_folds"]):
        raise ValueError(f"Unexpected eligible condition counts {eligible}")
    symbols = dict(zip(lines[0]["genes"], lines[0]["names"]))
    manifest = {
        **settings(cfg),
        "cases": cases,
        "genes": genes,
        "symbols": [symbols[g] for g in genes],
        "missing_target_ids": missing,
        "target_fold": {t: cases[i] for t, i in mapping.items()},
        "datasets": [
            build_line(root, cfg, line, li, genes, mapping, cases)
            for li, line in enumerate(lines)
        ],
    }
    save_effective_config(cfg, root / "data/config.yaml")
    manifest["tables"] = write_tables(root, manifest, lines, spec["control_label"])
    manifest["data_id"] = digest(manifest)
    atomic_json_save(manifest, root / "data/manifest.json")


def verify(root, cfg):
    """Validate metadata and every saved draw without requiring access to the raw matrices."""
    manifest = read_manifest(root / "data")
    spec = cfg["preprocess"]
    if any(manifest.get(k) != v for k, v in settings(cfg).items()):
        raise ValueError("Incompatible Pop-FM dataset configuration")
    for name, expected in manifest["tables"].items():
        if checksum(root / "data" / name) != expected:
            raise ValueError(f"Changed table {name}")
    cases = manifest["cases"]
    assigned = manifest["target_fold"]
    if Counter(assigned.values()) != {case: spec["targets_per_fold"] for case in cases}:
        raise ValueError("Incorrect target grouping")
    control = spec["control_label"]
    totals = np.zeros(len(cases), dtype=int)
    eligible = np.zeros((len(cases), len(manifest["datasets"])), dtype=int)
    tested = set()
    for li, entry in enumerate(manifest["datasets"]):
        name = entry["name"]
        with np.load(root / "data" / name / "rows.npz") as rows:
            labels, train, test = rows["labels"], rows["train"], rows["test"]
            if (
                train.shape != (len(cases), len(labels))
                or test.shape != train.shape
                or train.dtype != bool
                or test.dtype != bool
                or (train & test).any()
                or len(np.unique(rows["barcodes"])) != len(labels)
            ):
                raise ValueError(f"Invalid cell assignments in {name}")
        counts = Counter(labels)
        for fold, case in enumerate(cases):
            part = PopulationFold.load(root, manifest, case, name)
            expected_train = {
                t
                for t, n in counts.items()
                if t != control and assigned[t] != case and n >= spec["train_min_cells"]
            }
            expected_test = {
                t
                for t, n in counts.items()
                if t != control
                and assigned[t] == case
                and n >= spec["target_min_cells"]
            }
            if (
                set(part.train) - {control} != expected_train
                or set(part.test) != expected_test
            ):
                raise ValueError(f"Wrong conditions in {case} {name}")
            for t in expected_train | expected_test:
                if (
                    len(part.train[t] if t in expected_train else part.test[t])
                    != counts[t]
                ):
                    raise ValueError(f"Partial condition {case} {name} {t}")
            if control in counts and (
                len(part.train.get(control, ())) < cfg["cells"]
                or not np.array_equal(
                    train[fold, labels == control], train[0, labels == control]
                )
            ):
                raise ValueError(f"Inconsistent control rows for {name}")
            if not np.array_equal(
                np.stack(list(part.draws.values())),
                test_draws(part.test, cfg, fold, li),
            ):
                raise ValueError(f"Incorrect test draw sequence for {case} {name}")
            totals[fold] += len(expected_train)
            eligible[fold, li] = len(expected_test)
            tested.update(expected_test)
    if (
        not np.array_equal(eligible, spec["expected_folds"])
        or totals.tolist() != spec["expected_training"]
        or len(tested) != spec["expected_targets"]
    ):
        raise ValueError(f"Invalid fold counts: training {totals}, test {eligible}")
    print(
        f"Verified {eligible.sum()} conditions across {len(cases)} folds: {manifest['data_id']}"
    )
    return manifest


def prepare(cfg, *, verify_only=False):
    root = Path(cfg["runtime"]["output_root"])
    ev, spec = cfg["evaluation"], cfg["preprocess"]
    if not 0 < ev["reconstruction_rounds"] <= ev["rounds"]:
        raise ValueError("Invalid evaluation prefix")
    if (
        spec["train_min_cells"] < cfg["cells"]
        or spec["target_min_cells"] < 2 * cfg["cells"]
    ):
        raise ValueError("Insufficient cells for the specified population sizes")
    if verify_only:
        return verify(root, cfg)
    os.umask(0o077)
    root.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(root.parent / ".pop_fm/data.lock"):
        if root.exists():
            manifest = verify(root, cfg)
            lines, genes, _ = metadata(cfg)
            if genes != manifest["genes"]:
                raise ValueError("Gene order changed")
            for line, record in zip(lines, manifest["datasets"], strict=True):
                _, meta = aligned_matrix(line, genes, spec, Path(spec["output_root"]))
                if meta["sha256"] != record["sha256"]:
                    raise ValueError("Expression matrix changed")
            return manifest
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / root.name
            build(stage, cfg)
            manifest = verify(stage, cfg)
            stage.rename(root)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preprocess/pop_fm_dataset.yaml")
    parser.add_argument(
        "--cache", type=Path, help="Node-local expression matrix directory"
    )
    parser.add_argument(
        "--output", type=Path, help="Shared metadata and sampling directory"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check existing files offline"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.cache:
        cfg["preprocess"]["output_root"] = str(args.cache)
    if args.output:
        cfg["runtime"]["output_root"] = str(args.output)
    prepare(cfg, verify_only=args.verify)


if __name__ == "__main__":
    main()
