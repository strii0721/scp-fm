"""Offline checks of matching condition order, scores and raw distance records. Requires NumPy."""

import csv
import json
from pathlib import Path

import numpy as np

out = Path("../scp-fm/outputs")


def read(name):
    return json.loads((out / name).read_text())


def load(run, li, prefix=""):
    records = []
    for r in range(20):
        with np.load(out / f"exp_{run:03}" / f"{prefix}{li}_{r}.npz") as data:
            records.append(dict(data))
    return {k: np.stack([q[k] for q in records]) for k in records[0]}


def main():
    with (out / "exp_002_refine/summary/metrics.csv").open() as f:
        ref = next(q for q in csv.DictReader(f) if q["group"] == "tau")
    labels = read("exp_086/summary.json")["metrics"]
    tau = np.array([float(ref[k]) for k in labels])
    runs = {k: [] for k in [85, 86, 88, 89]}
    retrieval = []
    held = []
    maxdiff = 0
    all_targets = set()
    for li, n in enumerate([26, 23, 22]):
        expected = load(85, li)["conditions"]
        assert (expected == expected[:1]).all()
        all_targets.update(expected[0])
        for k, per_line in runs.items():
            d = load(k, li, "rt_" if k == 89 else "")
            np.testing.assert_array_equal(expected, d["conditions"])
            values = d["scores"]
            assert values.shape == ((20, n, 3, 100, 9) if k == 88 else (20, n, 3, 9))
            per_line.append(np.nanmean(values, axis=0).mean(1).mean(0))
        v = load(86, li, "audit_")
        np.testing.assert_array_equal(expected, v["conditions"])
        held.append(np.nanmean(v["scores"], axis=0).mean(2).mean(0))
        eta = load(86, li, "geo_")["real"]
        np.testing.assert_allclose(eta, load(86, li)["distances"][:, 0], rtol=1e-6)
        theta = load(87, li, "geo_")["real"]
        dist = np.hypot(0.001 * eta, theta)
        maxdiff = max(maxdiff, float(np.max(abs(d["dist"] - dist) / dist)))
        idx = np.arange(n)
        retrieval.append(
            np.mean([(dist.argmin(axis=a) == idx).mean() for a in [-1, -2]])
        )
    assert len(all_targets) == 55 and maxdiff < 1e-5
    np.testing.assert_allclose(
        np.mean(retrieval), read("exp_087/geometry.json")["estimate"][3]
    )
    np.testing.assert_allclose(
        np.mean(held, axis=0),
        [read("exp_086/heldout.json")[k] for k in ["raw", "ideal", "eta"]],
    )
    for k, values in runs.items():
        scores = np.mean(values, axis=0)
        raw = read(f"exp_{k:03}/" + ("roundtrip.json" if k == 89 else "summary.json"))
        assert labels == raw["metrics"]
        if k == 88:
            np.testing.assert_allclose(
                scores,
                np.loadtxt(out / "exp_088/replicates.csv", skiprows=1, delimiter=","),
            )
            np.testing.assert_allclose((scores <= tau).mean(0), raw["theta"]["rate"])
            assert (scores <= tau).all(1).mean() == raw["theta"]["joint"]
        else:
            np.testing.assert_allclose(scores, raw["values"])
            np.testing.assert_array_equal(scores <= tau, raw["passed"])
    print(
        "Verified 71 conditions, 55 targets, three seeds, 100 repeats, held-out controls and metric pullback. Max relative error:",
        maxdiff,
    )


if __name__ == "__main__":
    main()
