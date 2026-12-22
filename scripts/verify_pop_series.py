"""Check shared weights, X, Y and Z across four already verified Pop-FM reports."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired_scores(folder, prefix):
    """Archived reconstructions also contain separately flagged control rows."""
    scores = json.loads((folder / "scores.json").read_text())
    paired = {}
    rounds = set()
    for row in scores:
        if row.get("control", False):
            continue
        key = row["line"], row["condition"], row["repeat"]
        sample, repeat = row["sample_key"], row["repeat"]
        if (
            key in paired
            or (sample, repeat) in rounds
            or sample not in prefix
            or not 0 <= repeat < prefix[sample].shape[1]
        ):
            raise ValueError(f"Unexpected or duplicate knockdown score in {folder}")
        paired[key] = (row["draw_hash"], row["noise_hash"])
        rounds.add((sample, repeat))
    if not paired or len(paired) != sum(a.shape[1] for a in prefix.values()):
        raise ValueError(f"Unexpected knockdown score count in {folder}")
    return paired


def verify(root=Path("outputs"), first=1, compare_original=False):
    if first < 1 or (compare_original and first <= 4):
        raise ValueError("Expected a positive first experiment and non-overlapping series")
    tasks = [root / f"exp_{i:03}" for i in range(first, first + 4)]
    manifests = [json.loads((t / "data/manifest.json").read_text()) for t in tasks]
    if len({m["data_id"] for m in manifests}) != 1:
        raise ValueError("The four data manifests differ")
    if compare_original:
        original = [root / f"exp_{i:03}" for i in range(1, 5)]
        for old in original:
            if (
                json.loads((old / "data/manifest.json").read_text())["data_id"]
                != manifests[0]["data_id"]
            ):
                raise ValueError("Different split manifest")
    seen = {}
    noise, draws = 0, 0
    for task in tasks:
        jobs = json.loads((task / "summary/training.json").read_text())
        if len(jobs) != len({tuple(row["job"]) for row in jobs}):
            raise ValueError(f"Duplicate job in {task}")
        for row in jobs:
            case, seed, method = row["job"]
            key = case, seed, method
            if row["data_id"] != manifests[0]["data_id"]:
                raise ValueError(f"Unexpected dataset in {task}")
            pair = row["fit"]["key"], row["fit"]["weights_sha256"]
            if seen.setdefault(key, pair) != pair:
                raise ValueError(f"Different training identity or weights for {key}")
    if len(seen) != 45:
        raise ValueError(f"Expected 45 fits, got {len(seen)}")
    for case, seed, method in sorted(seen):
        if method != "pop":
            continue
        runs = [t / "runs" / f"{case}_pop_{seed}" for t in tasks]
        with np.load(runs[0] / "draws.npz") as data:
            prefix = {k: data[k][:, :20] for k in data.files}
        common = None
        if compare_original:
            before = [t / "runs" / f"{case}_pop_{seed}" for t in original]
            for old, new in zip(before, runs, strict=True):
                with np.load(old / "draws.npz") as x, np.load(new / "draws.npz") as y:
                    if set(x.files) != set(y.files) or not prefix.keys() <= set(x.files):
                        raise ValueError(f"Changed sample keys in {new}")
                    if any(not np.array_equal(x[k], y[k]) for k in prefix):
                        raise ValueError(f"Changed samples in {new}")

            if paired_scores(before[1], prefix) != paired_scores(runs[1], prefix):
                raise ValueError(f"Changed noise in {runs[1]}")
        for run in runs[1:]:
            with np.load(run / "draws.npz") as data:
                if any(not np.array_equal(data[k], x) for k, x in prefix.items()):
                    raise ValueError(f"Different retrieval and reconstruction samples in {run}")
                draws += sum(a.shape[1] for a in prefix.values())
            paired = paired_scores(run, prefix)
            if common is None:
                common = paired
            elif common != paired:
                raise ValueError(f"Different samples or noise in {run}")
            else:
                noise += len(paired)
    print(f"Verified {len(seen)} fits, {draws} X/Y prefix checks, {noise} X/Y/Z matches.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--compare-original", action="store_true")
    args = p.parse_args()
    verify(args.root, first=args.first, compare_original=args.compare_original)
    if args.compare_original:
        print("Original and revised manifests, knockdown draws and reconstruction noise agree.")
