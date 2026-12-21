"""Verify a complete experiment and summarize it without external runs or a GPU."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.cli.pop_checkpoint import training_key, verify_fit
from src.cli.preprocess import data_settings, digest, read_manifest
from src.cli.run_pop_fm_val import identity, job_id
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
        lines.append(SimpleNamespace(test=test))
    data = SimpleNamespace(lines=lines, case_index=idx)
    return {k: ids for _, _, k, ids in sampling_plan(data, cfg)}


def verify_job(cfg, path, job, data_id):
    record = json.loads((path / "done.json").read_text())
    if (
        tuple(record["job"]) != job
        or record["fingerprint"] != identity(cfg, job)
        or record["data_id"] != data_id
        or record["fit"] != verify_fit(path, cfg["train"], training_key(cfg, job, data_id))
    ):
        raise ValueError(f"Stale task or model in {path}")
    for name in ("draws.npz", "scores.json"):
        if checksum(path / name) != record["files"][name]:
            raise ValueError(f"File changed: {path / name}")
    return record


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
            with np.load(path / "draws.npz") as saved:
                if set(saved.files) != set(expected) or any(
                    not np.array_equal(saved[key], ids) for key, ids in expected.items()
                ):
                    raise ValueError(f"Inconsistent evaluation draws in {path}")
    dest = dest or root.parent / "summary"
    dest.mkdir(exist_ok=True, parents=True)
    if cfg["evaluation"]["task"] == "latent":
        from src.evaluation.latent_report import latent_report

        latent_report(cfg, root, dest, manifest)
    else:
        from src.evaluation.pop_fm_eval import real_report

        real_report(cfg, root, dest, manifest=manifest)
    atomic_json_save(records, dest / "training.json")
    print(f"Verified and aggregated {len(records)} runs in {dest}")
