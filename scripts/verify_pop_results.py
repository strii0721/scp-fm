"""Rebuild an experiment's reports from its own saved artifacts and compare them."""

import argparse
import itertools
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cli.eval_pop_fm import summarize, write_csv
from src.cli.pop_checkpoint import training_key, verify_fit
from src.cli.preprocess import read_manifest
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


def verify_checkpoints(output):
    """Audit saved fits without executing old source or accepting old scores for new jobs."""
    data_id = read_manifest(output / "data")["data_id"]
    cfg = load_config(output / "data/config.yaml")
    jobs = list(itertools.product(cfg["cases"], cfg["seeds"], cfg["methods"]))
    if Path(cfg["runtime"]["exp_name"]).name != output.name or not jobs:
        raise ValueError(f"Unexpected experiment in {output}")
    for job in jobs:
        path = output / "runs" / job_id(job)
        done = json.loads((path / "done.json").read_text())
        if tuple(done["job"]) != job or done["data_id"] != data_id:
            raise ValueError(f"Incorrect job or dataset in {path}")
        key = training_key(cfg, job, data_id)
        if key != done["fit"]["key"]:
            key = training_key(cfg, job, data_id, archived_revision=done["fit"]["revision"])
        if verify_fit(path, cfg["train"], key) != done["fit"]:
            raise ValueError(f"Training record mismatch in {path}")
    print(f"Verified {len(jobs)} checkpoints in {output}")


def verify(experiment, *, write_job_table=False, checkpoints_only=False):
    cfg = load_config(f"configs/experiments/{experiment}.yaml")
    output = Path(cfg["runtime"]["output_root"]) / experiment
    if "supervision" in cfg:
        from src.cli.supervision import arm_configs, report

        if not checkpoints_only:
            report(cfg, verify=True)
        for arm in arm_configs(cfg):
            if checkpoints_only:
                verify_checkpoints(output / arm)
            elif write_job_table:
                job_table(output / arm, Path(cfg["runtime"]["log_root"]) / experiment / arm)
        return
    if checkpoints_only:
        return verify_checkpoints(output)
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
    parser.add_argument("experiment", choices=["exp_001", "exp_002", "exp_003", "exp_004", "exp_012", "exp_015"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--checkpoints-only", action="store_true", help="audit stored fits at their recorded revisions"
    )
    mode.add_argument(
        "--job-table", action="store_true", help="check worker logs and export job_times.csv"
    )
    args = parser.parse_args()
    verify(args.experiment, write_job_table=args.job_table, checkpoints_only=args.checkpoints_only)
