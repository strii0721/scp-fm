"""Prepare and audit the shared Pop-FM train/test dataset without training models."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.pop_fm.pop_partitions import (
    PopulationData,
    grouped_rows,
    make_draws,
    masks,
    target_groups,
)
from src.evaluation.pop_fm.metrics.pop_mmd import fit_bandwidths
from src.preprocess.pop_fm.cache import digest, exclusive, read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import (
    aligned_matrix,
    checksum,
    metadata,
    train_statistics,
)
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save


def settings(cfg):
    """The same dataset can use different node-local matrix caches."""
    return {
        "schema": "pop-fm/fixed-train-test/1",
        "preprocess": {
            k: v for k, v in cfg["preprocess"].items() if k != "output_root"
        },
        "evaluation": cfg["evaluation"],
        "cells": cfg["cells"],
    }


def condition_table(line, groups, spec):
    """Record each condition once, including both reasons for exclusion."""
    name = line["name"]
    control = spec["control_label"]
    roles = {t: role for role, targets in groups.items() for t in targets}
    rows = []
    for t, n in sorted(line["counts"].items()):
        if t == control:
            continue
        if n < spec["train_min_cells"]:
            role = "under_minimum"
        elif roles[t] == "test" and n < spec["target_min_cells"]:
            role = "excluded_test_target"
        else:
            role = roles[t]
        rows.append((name, t, n, role))
    totals = Counter(row[-1] for row in rows)
    keys = ["under_minimum", "excluded_test_target", "fit", "validation", "test"]
    if [totals[k] for k in keys] != spec["expected_conditions"][name]:
        raise ValueError(f"Unexpected condition counts in {name}: {totals}")
    return rows


def matrix(line, genes, spec, record=None):
    """Allow checksum-verified replicas without overwriting an unlabelled matrix."""
    cache = Path(spec["output_root"])
    path = cache / (line["name"] + ".npy")
    if path.exists() and not path.with_suffix(".json").exists():
        if record is None:
            raise ValueError(f"Missing cache stamp for {path}. Choose another --cache")
        source = line["raw"].stat()
        identity = record["identity"]
        if (source.st_size, source.st_mtime_ns) != (
            identity["size"],
            identity["mtime"],
        ) or checksum(path) != record["sha256"]:
            raise ValueError(f"Unverified replica: {path}")
        return np.load(path, mmap_mode="r"), record
    return aligned_matrix(line, genes, spec, cache)


def build_line(root, cfg, line, li, genes, groups):
    spec, ev = cfg["preprocess"], cfg["evaluation"]
    labels, name = line["labels"], line["name"]
    fit, val, test = masks(labels, line["batches"], groups, spec, li)
    directory = root / "data" / name
    directory.mkdir(parents=True)
    rows = directory / "rows.npz"
    training = directory / "train.npz"
    stats = directory / "statistics.npz"
    draws = root / "sampling" / f"{name}.npz"
    np.savez_compressed(
        rows,
        labels=labels,
        train=fit | val,
        test=test,
        batches=line["batches"],
        barcodes=line["barcodes"],
    )
    fit_ids = np.flatnonzero(fit)
    np.savez_compressed(training, fit=fit_ids, validation=np.flatnonzero(val))
    testing = grouped_rows(labels, test)
    np.savez_compressed(
        draws, conditions=sorted(testing), pairs=make_draws(testing, cfg, li)
    )

    x, meta = matrix(line, genes, spec)
    # Internal validation rows must not influence feature selection or kernel parameters.
    explained = train_statistics(x, fit_ids, spec, ev, spec["split_seed"] + li, stats)
    widths = fit_bandwidths(
        x, [fit_ids], seed=[ev["seed"], li], scales=ev["mmd_scales"]
    )
    control = labels == spec["control_label"]
    counts = {}
    for role, mask in (("fit", fit), ("validation", val), ("test", test)):
        counts[role + "_conditions"] = len(np.unique(labels[mask & ~control]))
        counts[role + "_cells"] = int(mask.sum())
        counts[role + "_controls"] = int((mask & control).sum())
    print(name, counts, flush=True)
    return {
        **meta,
        "name": name,
        "original_shape": list(line["shape"]),
        "counts": counts,
        "explained": explained,
        "mmd_bandwidths": widths.tolist(),
        "files": {
            str(p.relative_to(root)): checksum(p)
            for p in (rows, training, stats, draws)
        },
    }


def build(root, cfg):
    spec = cfg["preprocess"]
    lines, genes, missing = metadata(cfg)
    groups = target_groups([line["counts"] for line in lines], spec)
    directory = root / "data"
    directory.mkdir(parents=True)
    (root / "sampling").mkdir()
    atomic_json_save(
        {
            "train": {"fit": groups["fit"], "validation": groups["validation"]},
            "test": groups["test"],
        },
        directory / "targets.json",
    )
    with (directory / "conditions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line", "condition", "cells", "role"])
        for line in lines:
            writer.writerows(condition_table(line, groups, spec))

    datasets = [
        build_line(root, cfg, line, li, genes, groups) for li, line in enumerate(lines)
    ]
    with (directory / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line", *datasets[0]["counts"]])
        for entry in datasets:
            writer.writerow([entry["name"], *entry["counts"].values()])
        writer.writerow(
            [
                "total",
                *[sum(d["counts"][k] for d in datasets) for k in datasets[0]["counts"]],
            ]
        )
    save_effective_config(cfg, directory / "config.yaml")
    symbols = dict(zip(lines[0]["genes"], lines[0]["names"]))
    manifest = {
        **settings(cfg),
        "genes": genes,
        "symbols": [symbols[g] for g in genes],
        "missing_target_ids": missing,
        "datasets": datasets,
        "tables": {
            f: checksum(directory / f)
            for f in ("conditions.csv", "summary.csv", "targets.json")
        },
    }
    manifest["data_id"] = digest(manifest)
    atomic_json_save(manifest, directory / "manifest.json")


def verify(root, cfg):
    """Replay the split and test draws from saved row metadata, without the raw matrices."""
    directory = root / "data"
    manifest = read_manifest(directory)
    spec = cfg["preprocess"]
    if any(manifest.get(k) != v for k, v in settings(cfg).items()):
        raise ValueError("Incompatible Pop-FM dataset configuration")
    for name, expected in manifest["tables"].items():
        if checksum(directory / name) != expected:
            raise ValueError(f"Changed table {name}")
    counts = []
    for entry in manifest["datasets"]:
        with np.load(directory / entry["name"] / "rows.npz") as rows:
            counts.append(Counter(rows["labels"]))
    groups = target_groups(counts, spec)
    saved = json.loads((directory / "targets.json").read_text())
    if {**saved["train"], "test": saved["test"]} != groups:
        raise ValueError("Incorrect test or internal validation targets")
    for li, entry in enumerate(manifest["datasets"]):
        name = entry["name"]
        data = PopulationData.load(root, entry)
        with np.load(directory / name / "rows.npz") as rows:
            labels = rows["labels"]
            if len(np.unique(rows["barcodes"])) != len(labels):
                raise ValueError(f"Duplicate barcodes in {name}")
            expected = masks(labels, rows["batches"], groups, spec, li)
        for mask, actual in zip(
            expected, (data.fit, data.validation, data.test), strict=True
        ):
            if not np.array_equal(
                np.flatnonzero(mask), np.sort(np.concatenate(list(actual.values())))
            ):
                raise ValueError(f"Cell membership changed in {name}")
        if any(
            len(rows) < cfg["cells"]
            for pool in (data.fit, data.validation)
            for rows in pool.values()
        ):
            raise ValueError(f"Undersized training condition in {name}")
        if not np.array_equal(
            np.stack(list(data.draws.values())), make_draws(data.test, cfg, li)
        ):
            raise ValueError(f"Incorrect test draw sequence for {name}")
    print(f"Verified fixed train/test dataset {manifest['data_id']}")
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
                with np.load(root / "data" / line["name"] / "rows.npz") as rows:
                    if any(
                        not np.array_equal(line[k], rows[k])
                        for k in ("labels", "barcodes", "batches")
                    ):
                        raise ValueError("Raw cell metadata changed")
                _, meta = matrix(line, genes, spec, record)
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
