"""Rebuild an experiment's reports from its own saved artifacts and compare them."""

import argparse
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cli.eval_pop_fm import summarize, write_csv
from src.cli.run_pop_fm_val import job_id
from src.utils.config import load_config


def job_table(output, logs):
    """Derive a timeline from verified run records, independent of console output."""
    data = json.loads((output / "summary/training.json").read_text())
    rows = []
    for record in sorted(data, key=lambda r: r["started"]):
        job = tuple(record["job"])
        name = job_id(job)
        path = logs / "runs" / f"{name}.log"
        content = path.read_text()
        if "\x00" in content or not content.rstrip().endswith(f"Finished {job}"):
            raise ValueError(f"Missing final worker log entry: {path}")
        start = json.loads((output / "runs" / name / "started.json").read_text())
        if any(record[k] != v for k, v in start.items()) or record["ended"] < record["started"]:
            raise ValueError(f"Inconsistent timestamps or identity in {name}")
        rows.append(
            {
                "job": name,
                "host": record["host"],
                "gpu": record["gpu"],
                "gpu_name": record["gpu_name"],
                "started_utc": datetime.fromtimestamp(record["started"], UTC).isoformat(),
                "ended_utc": datetime.fromtimestamp(record["ended"], UTC).isoformat(),
                "elapsed_seconds": round(record["ended"] - record["started"], 3),
                "epoch_count": record["fit"]["epochs_completed"],
                "best_epoch": record["fit"]["best"]["epoch"],
                "weights_sha256": record["fit"]["weights_sha256"],
                "revision": record["revision"],
            }
        )
    write_csv(logs / "job_times.csv", rows)
    print(f"Verified {len(rows)} worker logs in {logs}")


def verify(experiment, *, write_job_table=False):
    cfg = load_config(f"configs/experiments/{experiment}.yaml")
    output = Path(cfg["runtime"]["output_root"]) / experiment
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        summarize(cfg, output / "runs", target)
        for path in target.iterdir():
            actual = output / "summary" / path.name
            if path.suffix == ".npz":
                with np.load(path) as a, np.load(actual) as b:
                    if set(a.files) != set(b.files) or any(
                        not np.array_equal(a[k], b[k]) for k in a.files
                    ):
                        raise ValueError(f"Different bootstrap samples: {actual}")
            elif path.read_bytes() != actual.read_bytes():
                raise ValueError(f"Different report: {actual}")
    if write_job_table:
        job_table(output, Path(cfg["runtime"]["log_root"]) / experiment)
    print(f"Verified {experiment}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["exp_001", "exp_002", "exp_003", "exp_004"])
    parser.add_argument(
        "--job-table", action="store_true", help="check worker logs and export job_times.csv"
    )
    args = parser.parse_args()
    verify(args.experiment, write_job_table=args.job_table)
