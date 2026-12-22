"""Check shared weights, X, Y and Z across four already verified Pop-FM reports."""

import json
from pathlib import Path

import numpy as np


def knockdown_scores(folder):
    """Archived reconstructions also contain separately flagged control rows."""
    scores = json.loads((folder / "scores.json").read_text())
    return [row for row in scores if not row.get("control", False)]


def verify(root=Path("outputs")):
    tasks = [root / f"exp_{i:03}" for i in range(1, 5)]
    manifests = [json.loads((t / "data/manifest.json").read_text()) for t in tasks]
    if len({m["data_id"] for m in manifests}) != 1:
        raise ValueError("The four data manifests differ")
    seen = {}
    noise, draws = 0, 0
    for task in tasks:
        jobs = json.loads((task / "summary/training.json").read_text())
        for row in jobs:
            case, seed, method = row["job"]
            key = case, seed, method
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
        for run in runs[1:]:
            with np.load(run / "draws.npz") as data:
                if any(not np.array_equal(data[k], x) for k, x in prefix.items()):
                    raise ValueError(f"Different retrieval and reconstruction samples in {run}")
                draws += sum(a.shape[1] for a in prefix.values())
            scores = knockdown_scores(run)
            paired = {
                (r["line"], r["condition"], r["repeat"]): (r["draw_hash"], r["noise_hash"])
                for r in scores
            }
            if len(paired) != len(scores) or len(scores) != sum(a.shape[1] for a in prefix.values()):
                raise ValueError(f"Unexpected knockdown score count in {run}")
            if common is None:
                common = paired
            elif common != paired:
                raise ValueError(f"Different samples or noise in {run}")
            else:
                noise += len(paired)
    print(f"Verified {len(seen)} fits, {draws} X/Y prefix checks, {noise} X/Y/Z matches.")


if __name__ == "__main__":
    verify()
