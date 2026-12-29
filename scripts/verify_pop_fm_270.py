"""Independently verify saved EXP_269/270 scores without checkpoints or the cell files.

Usage: python scripts/verify_pop_fm_270.py /path/to/scp-fm/outputs
Neither the training package nor a GPU is needed for the archived scores.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(folder, n, test):
    meta = read(folder / "summary.json")
    seeds = [17, 43, 89] if test else [17]
    require(
        len(set(meta["conditions"])) == len(meta["conditions"]) == n,
        "number of conditions",
    )
    require(
        meta["seeds"] == seeds and meta["n"] == 128 and meta["rounds"] == 4, "design"
    )
    refpath = folder / "reference.npz"
    require(sha(refpath) == meta["reference"], "reference checksum")
    with np.load(refpath) as f:
        ids = f["ids"]
        require(
            ids.shape == (n, 128) and np.unique(ids).size == ids.size, "repeated input"
        )
        require(
            hashlib.sha256(ids.tobytes()).hexdigest() == meta["input_hash"],
            "draw mismatch",
        )
        ref = f["ref"]
        require(
            ref.shape == (n, 1000, 9) and np.isfinite(ref).all(), "reference dimensions"
        )
        means = ref.mean(axis=0)
        tau = np.partition(means, 949, axis=0)[949]
        np.testing.assert_array_equal(tau, meta["tau"])
    cache = {}
    for label, record in meta["results"].items():
        path = folder / (label + ".npz")
        require(sha(path) == record["sha256"], "checksum " + label)
        with np.load(path) as f:
            arr = f["a"]
            require(
                arr.shape == (n, 4, 10) and np.isfinite(arr).all(),
                "invalid score " + label,
            )
        by_round = arr.mean(axis=0)
        np.testing.assert_allclose(record["rounds"], by_round, atol=1e-12, rtol=0)
        np.testing.assert_allclose(record["mean"], arr.mean((0, 1)), atol=1e-12, rtol=0)
        require(
            record["count"] == np.sum(arr.mean((0, 1))[:9] <= tau), "threshold count"
        )
        require(
            record["joint"] == np.sum(np.all(by_round[:, :9] <= tau, axis=1)),
            "joint rate",
        )
        require(
            (arr[:, :, 9] >= 0).all() and (arr[:, :, 9] <= arr[:, :, 0] + 1e-6).all(),
            "W2 lower bound",
        )
        if label.startswith("empirical_"):
            require((arr[:, :, 9] == 0).all(), "empirical support")
        cache[label] = arr
    require(len(cache) == (24 if test else 13), "arms")
    if not test:
        return meta
    report = read(folder / "report.json")
    for source, expected in report["sources"].items():
        require(
            sha(folder / (source + ".json")) == expected, "unmatched report " + source
        )
    for name, item in report["reconstruction"].items():
        scores = np.stack([cache[f"{name}_{seed}"] for seed in seeds])
        avg = scores.mean((1, 2))
        np.testing.assert_allclose(item["by_seed"], avg, rtol=0, atol=1e-12)
        np.testing.assert_allclose(item["mean"], avg.mean(0), rtol=0, atol=1e-12)
        require(
            item["count"] == np.sum(avg[:, :9] <= tau, axis=1).tolist(),
            "seed decision " + name,
        )
    geo = read(folder / "geometry.json")["results"]
    for name, item in report["encoding"].items():
        keys = (
            [name]
            if name in ("mean", "gamma")
            else [name + "_" + str(i) for i in seeds]
        )
        votes = np.mean([geo[k]["votes"] for k in keys], axis=0)
        np.testing.assert_allclose(np.trace(votes) / n, item["hit"], atol=1e-12, rtol=0)
    audit = read(folder / "zero_audit.json")
    require(
        all(audit[k] == meta[k] for k in ("input_hash", "counts", "conditions")),
        "zero diagnostic",
    )
    replay = np.asarray([r["replay"] for r in audit["rows"]])
    actual = np.concatenate([cache[f"gamma_{s}"][:, :, 7] for s in seeds], axis=1)
    np.testing.assert_allclose(replay[:, :, 0], actual, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        audit["summary"]["paired"], replay.mean(axis=(0, 1)), rtol=0, atol=1e-12
    )
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs", type=Path)
    args = parser.parse_args()
    for name, v, n in [("rpe1", 17, 89), ("norman", 27, 101)]:
        base = args.outputs / "exp_269"
        path = args.outputs / "exp_270" / name
        val = inspect(base / "val" / name, v, False)
        test = inspect(path, n, True)
        require(
            not (set(val["conditions"]) & set(test["conditions"])),
            "overlapping validation and test",
        )
        require(
            val["basis"] == test["basis"] == sha(base / name / "metrics.npz"),
            "training basis",
        )
        require(
            all(test["models"][k] == m for k, m in val["models"].items()),
            "weights changed after validation",
        )
        for label, expected in test["models"].items():
            require(
                read(base / name / (label + ".json"))["sha256"] == expected,
                "training manifest",
            )
        print(
            f"{name}: {v} validation, {n} test, {n * 96} generated batches, {n * 12} zero-error replays OK"
        )


if __name__ == "__main__":
    main()
