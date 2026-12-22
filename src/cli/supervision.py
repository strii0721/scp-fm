"""Run two matched supervision arms, keeping their models and reports separate."""

from __future__ import annotations

import copy
import csv
import fcntl
import json
import tempfile
from pathlib import Path

import numpy as np

from src.preprocess.pop_fm_preprocess import checksum


def arm_configs(cfg):
    configs = {}
    for arm in ("independent", "same"):
        arm_cfg = copy.deepcopy(cfg)
        arm_cfg["runtime"]["exp_name"] += "/" + arm
        arm_cfg["train"]["supervision"] = arm
        configs[arm] = arm_cfg
    return configs


def output(cfg):
    return Path(cfg["runtime"]["output_root"]) / cfg["runtime"]["exp_name"]


def baseline(cfg):
    spec = cfg["supervision"]
    root = Path(cfg["runtime"]["output_root"]) / spec["baseline"]
    path = root / "summary/training.json"
    if checksum(path) != spec["training_sha256"]:
        raise ValueError(f"Incorrect archived training records in {root}")
    return root, {tuple(r["job"]): r for r in json.loads(path.read_text())}


def prepare_arms(cfg):
    from src.cli.run_pop_fm_val import prepare_experiment

    _, records = baseline(cfg)
    for arm_cfg in arm_configs(cfg).values():
        manifest = prepare_experiment(arm_cfg)
        if any(r["data_id"] != manifest["data_id"] for r in records.values()):
            raise ValueError("The registered data partition has changed")


def work_pairs(cfg, jobs):
    """A worker owns both models of a fold/seed pair, even over shared NFS."""
    from src.cli.run_pop_fm_val import job_id, work

    configs = arm_configs(cfg)
    locks = output(cfg) / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        name = job_id(job)
        with (locks / (name + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            for arm_cfg in configs.values():
                dest = output(arm_cfg) / "runs" / name
                if not (dest / "done.json").exists():
                    work(arm_cfg, [job])


def check_training_pair(a, b):
    if a["initial_sha256"] != b["initial_sha256"]:
        raise ValueError("Different initial encoder or decoder weights")
    if a["job"] != b["job"] or a["data_id"] != b["data_id"]:
        raise ValueError("Different jobs or splits")
    if a["fit"]["key"] == b["fit"]["key"]:
        raise ValueError("The two training objectives must not share a checkpoint")


def check_histories(first, second):
    valid = {r["validation_pair_sha256"] for h in (first, second) for r in h}
    if len(valid) != 1:
        raise ValueError("Unmatched or changing validation samples")
    fields = ("epoch", "train_pair_sha256", "min_cells", "max_cells", "total_cells")
    # Independent early stopping can produce histories of different lengths.
    for a, b in zip(first, second):
        if any(a[k] != b[k] for k in fields):
            raise ValueError("Unmatched training draws")


def check_evaluation(records, original, source_path, folders, gated):
    """Check per-condition sample identities, random streams and empirical references."""
    if checksum(source_path / "scores.json") != original["files"]["scores.json"]:
        raise ValueError(f"Changed source predictions at {source_path}")
    expected = json.loads((source_path / "scores.json").read_text())
    keys = ("sample_key", "line", "condition", "repeat", "draw_hash", "noise_hash")
    keys += ("gate_stream", "gate_hash") if gated else ("generation_stream",)
    for record, path in zip(records, folders, strict=True):
        if record["data_id"] != original["data_id"] or record["job"] != original["job"]:
            raise ValueError(f"Changed data or fold at {path}")
        for name in ("references.npz", "mmd_bandwidths.json"):
            if record["files"][name] != original["files"][name]:
                raise ValueError(f"Changed reference at {path}/{name}")
        actual = json.loads((path / "scores.json").read_text())
        for ref, row in zip(expected, actual, strict=True):
            for field in keys:
                if ref[field] != row[field]:
                    raise ValueError(f"Unpaired {field} in {path}")


def compare_reports(cfg, reports, root, dest):
    from src.cli.eval_pop_fm import write_csv
    from src.cli.run_pop_fm_val import job_id

    old_root, originals = baseline(cfg)
    arms = list(reports)
    runs = [json.loads((dest / k / "summary/training.json").read_text()) for k in arms]
    checks = []
    for a, b in zip(*runs, strict=True):
        check_training_pair(a, b)
        job = tuple(a["job"])
        name = job_id(job)
        folders = [root / k / "runs" / name for k in arms]
        histories = [
            json.loads((path / "history.json").read_text()) for path in folders
        ]
        check_histories(*histories)
        check_evaluation(
            [a, b],
            originals[job],
            old_root / "runs" / name,
            folders,
            cfg["model"].get("zero_gate", False),
        )
        checks.append(
            {
                "job": name,
                "initial_sha256": a["initial_sha256"],
                "validation_pair_sha256": histories[0][0]["validation_pair_sha256"],
                "paired_epochs": min(map(len, histories)),
                "min_cells": min(r["min_cells"] for r in histories[0]),
                "max_cells": max(r["max_cells"] for r in histories[0]),
            }
        )
    target = dest / "summary"
    target.mkdir(parents=True, exist_ok=True)
    write_csv(target / "pairs.csv", checks)
    with (old_root / "summary/metrics.csv").open() as f:
        archived = list(csv.DictReader(f))
    if any(
        list(r["metrics"]) != [d["metric"] for d in archived] for r in reports.values()
    ):
        raise ValueError("Incomplete or reordered evaluation metrics")
    metrics = []
    for original in archived:
        key = original["metric"]
        scores = {k: v["metrics"][key] for k, v in reports.items()}
        if any(s["tau"] != float(original["tau"]) for s in scores.values()):
            raise ValueError(f"Different empirical limits for {key}")
        values = {k: score["t_model"] for k, score in scores.items()}
        metrics.append(
            {
                "metric": key,
                **values,
                "baseline": float(original["t_model"]),
                "tau": float(original["tau"]),
                "independent_minus_same": values["independent"] - values["same"],
            }
        )
    write_csv(target / "metrics.csv", metrics)


def report(cfg, *, verify=False):
    from src.cli.eval_pop_fm import summarize

    root = output(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) if verify else root
        reports = {
            arm: summarize(arm_cfg, root / arm / "runs", out / arm / "summary")
            for arm, arm_cfg in arm_configs(cfg).items()
        }
        compare_reports(cfg, reports, root, out)
        if verify:
            for path in out.rglob("*"):
                if not path.is_file():
                    continue
                other = root / path.relative_to(out)
                if path.suffix == ".npz":
                    with np.load(path) as a, np.load(other) as b:
                        if set(a.files) != set(b.files) or any(
                            not np.array_equal(a[k], b[k]) for k in a.files
                        ):
                            raise ValueError(f"Different reference draws at {other}")
                elif path.read_bytes() != other.read_bytes():
                    raise ValueError(f"Changed report at {other}")
    print(f"Checked paired training and test draws in {root}")
