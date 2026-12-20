"""Aggregate complete, matched Pop-FM jobs. Never silently drop a failed seed."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np

from src.cli.run_pop_fm_val import identity, job_id
from src.evaluation.simulation import interval, ratio
from src.utils.io import atomic_json_save


def write_csv(path: Path, rows: list[dict]):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def simulation_report(cfg, root, dest):
    rows, paired = [], []
    for case, seed in itertools.product(cfg["cases"], cfg["seeds"]):
        paths = {m: root / job_id((case, seed, m)) for m in cfg["methods"]}
        arrays = {}
        for method, path in paths.items():
            report = json.loads((path / "scores.json").read_text())
            with np.load(path / "rounds.npz") as archive:
                arrays[method] = dict(archive)
            for scenario in ("test", "null"):
                for item in ["model", "raw"] if method == "pop" else ["model"]:
                    rows.append(
                        dict(
                            case=case,
                            seed=seed,
                            scenario=scenario,
                            method=method if item == "model" else "raw",
                            fixed_distance=report.get("fixed", {}).get(item),
                            **report[f"{scenario}_{item}"],
                        )
                    )
        for scenario in ("test", "null"):
            key = scenario + "_raw"
            np.testing.assert_array_equal(arrays["pop"][key], arrays["nonlinear"][key])
            a, b = [arrays[m][scenario + "_model"] for m in ("pop", "nonlinear")]
            n = cfg["evaluation"]["repeats"]
            assert a.shape == b.shape == (n, 2)
            rng = np.random.default_rng([cfg["evaluation"]["seed"], seed, int(cfg["smoke"]), 91])
            idx = rng.integers(n, size=(cfg["evaluation"]["bootstrap"], n))
            diff = float(ratio(a) - ratio(b))
            paired.append(
                {
                    "case": case,
                    "seed": seed,
                    "scenario": scenario,
                    "R_pop_minus_nonlinear": diff if np.isfinite(diff) else None,
                    "ci": interval(ratio(a[idx]) - ratio(b[idx])),
                }
            )
    write_csv(dest / "metrics.csv", rows)
    write_csv(dest / "paired.csv", paired)
    atomic_json_save({"scores": rows, "paired": paired}, dest / "summary.json")


def summarize(cfg, root):
    dest = root.parent / ("smoke_summary" if cfg["smoke"] else "summary")
    dest.mkdir(exist_ok=True, parents=True)
    records = []
    for job in itertools.product(cfg["cases"], cfg["seeds"], cfg["methods"]):
        path = root / job_id(job) / "done.json"
        record = json.loads(path.read_text())
        if record["fingerprint"] != identity(cfg, job):
            raise ValueError(f"Config mismatch for {path}")
        records.append(record)
    if len({r["data_id"] for r in records}) != 1:
        raise ValueError("Different preprocessing versions")
    atomic_json_save(records, dest / "training.json")
    if cfg["runtime"]["exp_name"] == "exp_001":
        simulation_report(cfg, root, dest)
    else:
        from src.evaluation.pop_fm_eval import real_report

        real_report(cfg, root, dest)
    print(f"Aggregated {len(records)} runs in {dest}")
