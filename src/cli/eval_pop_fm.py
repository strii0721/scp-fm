"""Verify a complete experiment and summarize it without external runs or a GPU."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.cli.pop_checkpoint import training_key, verify_fit
from src.cli.preprocess import data_settings, digest, read_manifest
from src.cli.run_pop_fm_val import artifacts, identity, job_id
from src.data.pop_dataset import sampling_plan
from src.preprocess.pop_fm_preprocess import checksum
from src.preprocess.pop_splits import EVAL, POOL
from src.utils.io import atomic_json_save


def write_csv(path: Path, rows: list[dict]):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def expected_draws(cfg, directory, manifest, case):
    """Rebuild the test pools from saved indices, without opening expression matrices."""
    idx = manifest["cases"].index(case)
    lines = []
    for row in manifest["datasets"]:
        path = directory / row["name"] / "rows.npz"
        if checksum(path) != row["row_hash"]:
            raise ValueError(f"Changed source indices: {path}")
        with np.load(path) as saved:
            labels, split = saved["labels"], saved["splits"][idx]
        test = {}
        for target in row["reports"][case]["candidates"]:
            ids = np.flatnonzero(labels == target)
            test[target] = (ids[split[ids] == POOL], ids[split[ids] == EVAL])
        lines.append(SimpleNamespace(name=row["name"], test=test))
    data = SimpleNamespace(lines=lines, case_index=idx)
    return {
        k: (line.name, label, line.test[label], ids)
        for line, label, k, ids in sampling_plan(data, cfg)
    }


def verify_job(cfg, path, job, data_id):
    record = json.loads((path / "done.json").read_text())
    expected_key = training_key(cfg, job, data_id)
    if cfg["model"].get("version", 1) == 1 and record["fit"]["key"] != expected_key:
        expected_key = training_key(cfg, job, data_id, archived_revision=record["fit"]["revision"])
    if (
        tuple(record["job"]) != job
        or record["fingerprint"] != identity(cfg, job)
        or record["data_id"] != data_id
        or record["fit"] != verify_fit(path, cfg["train"], expected_key)
    ):
        raise ValueError(f"Stale task or model in {path}")
    for name in artifacts(cfg):
        if checksum(path / name) != record["files"][name]:
            raise ValueError(f"File changed: {path / name}")
    return record


def verify_samples(cfg, path, expected):
    with np.load(path / "draws.npz") as saved:
        if set(saved.files) != set(expected) or any(
            not np.array_equal(saved[key], ids) for key, (_, _, _, ids) in expected.items()
        ):
            raise ValueError(f"Inconsistent evaluation draws in {path}")
    if cfg["evaluation"]["task"] == "latent":
        return
    for row in json.loads((path / "scores.json").read_text()):
        line, label, _, ids = expected[row["sample_key"]]
        if (
            line != row["line"]
            or label != row["condition"]
            or (row["draw_hash"] != hashlib.sha256(ids[:, row["repeat"]].tobytes()).hexdigest())
        ):
            raise ValueError(f"Incorrect sample identity in {path}")
    if cfg["evaluation"]["task"] != "reconstruction":
        return
    from src.evaluation.pop_reference import validate_positions

    control = cfg["preprocess"]["control_label"]
    with np.load(path / "references.npz") as saved:
        keys = {k for k, (_, label, _, _) in expected.items() if label != control}
        if set(saved.files) != {k + s for k in keys for s in ("_positions", "_sw2")}:
            raise ValueError(f"Incomplete references in {path}")
        for k in keys:
            _, _, pools, ids = expected[k]
            validate_positions(
                saved[k + "_positions"], pools, ids, cfg["evaluation"]["reference"]["repeats"]
            )


def summarize(cfg, root, dest=None):
    directory = root.parent / "data"
    manifest = read_manifest(directory)
    if (directory / "settings.sha256").read_text() != digest(data_settings(cfg)):
        raise ValueError("Preprocessing settings have changed")
    records = []
    for case in cfg["cases"]:
        expected = expected_draws(cfg, directory, manifest, case)
        for seed, method in itertools.product(cfg["seeds"], cfg["methods"]):
            job = case, seed, method
            path = root / job_id(job)
            records.append(verify_job(cfg, path, job, manifest["data_id"]))
            verify_samples(cfg, path, expected)
    dest = dest or root.parent / "summary"
    dest.mkdir(exist_ok=True, parents=True)
    if cfg["evaluation"]["task"] == "latent":
        from src.evaluation.latent_report import latent_report

        latent_report(cfg, root, dest, manifest)
    elif cfg["evaluation"]["task"] == "reconstruction":
        from src.evaluation.pop_reference import reconstruction_report

        reconstruction_report(cfg, root, dest, manifest)
    else:
        from src.evaluation.pop_fm_eval import comparison_report

        comparison_report(cfg, root, dest, manifest=manifest)
    atomic_json_save(records, dest / "training.json")
    print(f"Verified and aggregated {len(records)} runs in {dest}")
