"""Recompute registered statistics and verify saved sampling indices on a compute node."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml


def read(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_training(root):
    training = read(root / "summary/training.json")
    jobs = {}
    for rec in training:
        case, seed, method = rec["job"]
        folder = root / "runs" / f"{case}_{method}_{seed}"
        assert rec == read(folder / "done.json")
        config = yaml.safe_load((folder / "config.yaml").read_text())
        history = read(folder / "history.json")
        assert not config["smoke"] and len(history) == config["train"]["epochs"]
        assert min(history, key=lambda x: x["validation"]) == rec["best"]
        assert all(np.isfinite(v) for row in history for v in row.values())
        assert (folder / "best.pt").stat().st_size > 0 and not (folder / "resume.pt").exists()
        assert (case, seed, method) not in jobs
        jobs[case, seed, method] = folder
    assert jobs
    expected = {(c, s, m) for c in config["cases"] for s in config["seeds"] for m in config["methods"]}
    assert set(jobs) == expected
    print(f"Checked histories, checkpoints and validation minima for {len(jobs)} models")
    return jobs, config


def check_simulation(root, jobs, config):
    data = read(root / "summary/summary.json")
    series = {(x["case"], x["seed"], x["scenario"], x["method"]): x for x in data["scores"]}
    paired = {(x["case"], x["seed"], x["scenario"]): x for x in data["paired"]}
    ev = config["evaluation"]
    n = ev["repeats"]
    for case, seed in sorted({(c, s) for c, s, _ in jobs}):
        idx = np.random.default_rng([ev["seed"], seed, 0, 91]).integers(n, size=(ev["bootstrap"], n))
        for scenario in ["test", "null"]:
            distances = {}
            for method in config["methods"]:
                with np.load(jobs[case, seed, method] / "rounds.npz") as f:
                    x, raw = f[scenario + "_model"], f[scenario + "_raw"]
                if "raw" in distances:
                    np.testing.assert_array_equal(raw, distances["raw"])
                distances[method] = x
                distances["raw"] = raw
            boot = {}
            for m, x in distances.items():
                assert x.shape == (n, 2)
                r = series[case, seed, scenario, m]
                w, d = x.T
                np.testing.assert_allclose(
                    [w.mean(), d.mean(), d.mean() / w.mean() - 1], [r["W"], r["D"], r["R"]], atol=1e-12
                )
                boot[m] = d[idx].sum(1) / w[idx].sum(1) - 1
                np.testing.assert_allclose(np.percentile(boot[m], [2.5, 97.5]), r["R_ci"], atol=1e-12)
            ci = np.percentile(boot["pop"] - boot["nonlinear"], [2.5, 97.5])
            np.testing.assert_allclose(ci, paired[case, seed, scenario]["ci"], atol=1e-12, rtol=1e-10)
    print(f"Verified {len(series)} summaries and {len(paired)} paired intervals")


def check_indices(line_dir, case_id, target, draws, row_data):
    if line_dir not in row_data:
        with np.load(line_dir / "rows.npz") as archive:
            row_data[line_dir] = (archive["labels"], archive["splits"])
    labels, splits = row_data[line_dir]
    x, y, background = draws
    assert np.all(splits[case_id, x] == 2) and np.all(splits[case_id, y] == 3)
    assert np.all(splits[case_id, background] == 0)
    assert np.all(labels[x] == target) and np.all(labels[y] == target)
    for pool in (x, y):
        assert np.all(np.diff(np.sort(pool, axis=1), axis=1) > 0)


def check_reconstruction(root, jobs, config):
    """Check every draw and reproduce SW2 for the first saved repetition of each condition."""
    meta = read(root / "data/manifest.json")
    row_data, projection, index_by_group = {}, {}, {}
    examples, condition_draws = 0, 0
    ev = config["evaluation"]
    for (case, seed, _), path in jobs.items():
        pairs = read(path / "scores.json")
        case_id = meta["cases"].index(case)
        with np.load(path / "example_pca.npz") as sample, np.load(path / "draws.npz") as ids:
            for row in pairs:
                if row["repeat"] or row["comparison"] != "generated_holdout":
                    continue
                t, l, key = row["condition"], row["line"], row["sample_key"]
                group = (case, seed, l, t)
                draws = ids[key]
                assert draws.shape == (3, ev["repeats"], config["cells"])
                line_dir = root / "data" / l
                check_indices(line_dir, case_id, t, draws, row_data)
                np.testing.assert_array_equal(index_by_group.setdefault(group, draws), draws)
                condition_draws += draws.shape[1]
                if (case, l) not in projection:
                    with np.load(line_dir / f"{case}.npz") as stats:
                        projection[case, l] = stats["directions"]
                _, x_hat, y, _ = sample[key].astype(np.float64)
                d = projection[case, l]
                u, v = np.sort(x_hat @ d, axis=0), np.sort(y @ d, axis=0)
                dist = np.sqrt(np.mean((u - v) ** 2))
                centered = np.sqrt(np.mean(((u - u.mean(0)) - (v - v.mean(0))) ** 2))
                np.testing.assert_allclose(
                    [dist, centered], [row["sw2"], row["centered_sw2"]], atol=1e-10
                )
                examples += 1
    n = sum(
        len(entry["reports"][case]["candidates"])
        for case in config["cases"]
        for entry in meta["datasets"]
    )
    assert examples == n * len(config["seeds"]) * len(config["methods"])
    print(f"Verified pool assignment, distinct cells and method pairing for {condition_draws} draws")
    print(f"Recomputed both projected distances for {examples} saved examples")
    values = defaultdict(list)
    for row in table(root / "summary/draws.csv"):
        if row["split"] == "B" and row["control"] == "False" and row["comparison"] == "generated_holdout":
            values[row["method"], row["line"], row["condition"]].append(float(row["sw2"]))
    by_line = defaultdict(dict)
    for (method, line, target), scores in values.items():
        assert len(scores) == len(config["seeds"]) * ev["repeats"]
        if method == "pop":
            by_line[line][target] = np.mean(scores) - np.mean(values["nonlinear", line, target])
    primary = read(root / "summary/summary.json")["primary"]
    diff = np.mean([np.mean(list(vals.values())) for vals in by_line.values()])
    np.testing.assert_allclose(diff, primary["sw2_pop_minus_nonlinear"], atol=1e-12)
    bootstrap = np.load(root / "summary/bootstrap.npy")
    assert len(bootstrap) == ev["bootstrap"]
    # Rebuild the bootstrap independently with multiplicity weights, so a target
    # sampled twice receives twice the weight in every line where it is present.
    targets = sorted({t for vals in by_line.values() for t in vals})
    assert len(targets) == primary["n_targets"]
    rng = np.random.default_rng(ev["seed"])
    weighted = []
    rejected = 0
    while len(weighted) < len(bootstrap):
        pick = rng.choice(len(targets), size=len(targets), replace=True)
        w = np.bincount(pick, minlength=len(targets))
        means = []
        for vals in by_line.values():
            weights = np.array([w[targets.index(t)] for t in vals])
            if weights.sum() == 0:
                break
            means.append(np.average(list(vals.values()), weights=weights))
        if len(means) == len(by_line):
            weighted.append(np.mean(means))
        else:
            rejected += 1
    np.testing.assert_allclose(bootstrap, weighted, atol=1e-12, rtol=1e-10)
    assert rejected == primary["resampled_empty_lines"]
    np.testing.assert_allclose(np.percentile(weighted, [2.5, 97.5]), primary["ci"], atol=1e-12)
    print(f"Verified the primary paired difference: {diff:.8f} over {primary['n_targets']} targets")


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions when running the audit")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["exp_001", "exp_002"])
    exp = parser.parse_args().experiment
    root = Path("outputs") / exp
    jobs, cfg = check_training(root)
    (check_simulation if exp == "exp_001" else check_reconstruction)(root, jobs, cfg)


if __name__ == "__main__":
    main()
