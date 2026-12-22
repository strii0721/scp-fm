"""Audit and compare paired EXP_002 and EXP_010 population reconstructions."""

import argparse
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.compare_pop_series import KEY, indexed, reference_check, rows, save
from src.cli.preprocess import read_manifest
from src.cli.run_pop_fm_val import job_id
from src.evaluation.pop_reference import threshold
from src.evaluation.pop_stats import group_average
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config

MODELS = ("exp_002", "exp_010")
METRICS = ("input", "holdout")
FIELDS = [f"{model}_{metric}" for model in MODELS for metric in METRICS]


def protocol(path, experiment):
    """Ignore machine-specific paths and validate the sole model change separately."""
    cfg = load_config(path)
    if cfg.pop("runtime")["exp_name"] != experiment:
        raise ValueError(f"Wrong experiment in {path}")
    normalize = experiment == "exp_002"
    if cfg["model"].pop("normalize_value_input", True) is not normalize:
        raise ValueError(f"Unexpected Value input normalization in {path}")
    cfg["preprocess"].pop("output_root", None)
    return cfg


def check_data(folders):
    """Check the archived and current inputs before fitting or comparing."""
    cfg = protocol(REPO / "configs/experiments/exp_002.yaml", "exp_002")
    manifest = read_manifest(folders[0] / "data")
    for folder in folders:
        d = folder / "data"
        if protocol(d / "config.yaml", folder.name) != cfg:
            raise ValueError(f"Protocol does not match EXP_002 in {folder}")
        if read_manifest(d) != manifest:
            raise ValueError("Different data manifests")
        for line in manifest["datasets"]:
            directory = d / line["name"]
            if checksum(directory / "rows.npz") != line["row_hash"]:
                raise ValueError(f"Changed cell assignments in {directory}")
            for case in cfg["cases"]:
                if checksum(directory / f"{case}.npz") != line["statistics"][case]["sha256"]:
                    raise ValueError(f"Changed training statistics in {directory} for {case}")
    print(f"Verified EXP_002 and EXP_010 protocols, splits and PCA for {manifest['data_id']}")
    return cfg, manifest


def training(folder, data_id, jobs, cfg):
    result = {}
    for record in json.loads((folder / "summary/training.json").read_text()):
        job = tuple(record["job"])
        if job not in jobs or job in result or record["data_id"] != data_id:
            raise ValueError(f"Unexpected fit or data in {folder}")
        path = folder / "runs" / job_id(job)
        if protocol(path / "config.yaml", folder.name) != cfg:
            raise ValueError(f"Different training or evaluation protocol in {path}")
        result[job] = record
    if result.keys() != jobs:
        raise ValueError(f"Missing fits in {folder}")
    return result


def paired_draws(folders, manifest, jobs, cfg):
    old, new = map(indexed, folders)
    expected = {
        (case, str(seed), line["name"], label, str(r))
        for case, seed, _ in jobs
        for line in manifest["datasets"]
        for label in line["reports"][case]["candidates"]
        if label != cfg["preprocess"]["control_label"]
        for r in range(cfg["evaluation"]["repeats"])
    }
    count = sum(map(sum, cfg["preprocess"]["expected_folds"])) * len(cfg["seeds"])
    if (
        old.keys() != expected
        or new.keys() != expected
        or len(new) != count * cfg["evaluation"]["repeats"]
        or len(rows(folders[1], "draws.csv")) != len(new)
    ):
        raise ValueError("Missing or unexpected knockdown draws")
    for key in sorted(expected):
        row = dict(zip(KEY, key, strict=True))
        for field in ("draw_hash", "noise_hash", "sample_key"):
            if not old[key][field] or old[key][field] != new[key][field]:
                raise ValueError(f"Different {field} for {key}")
            row[field] = old[key][field]
        for metric in METRICS:
            for model, data in zip(MODELS, (old, new), strict=True):
                value = float(data[key][f"generated_{metric}_sw2"])
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid distance for {key}")
                row[f"{model}_{metric}"] = value
            row[f"delta_{metric}"] = row[f"exp_010_{metric}"] - row[f"exp_002_{metric}"]
        yield row


def check_run(folders, job, records, draws, cfg, real):
    """Match both input pools by row ID, then audit the third-sample replicates."""
    for field in ("encoder_parameters", "decoder_parameters"):
        if records[0][field] != records[1][field]:
            raise ValueError(f"Different {field} for {job}")
    if records[0]["fit"]["key"] == records[1]["fit"]["key"]:
        raise ValueError(f"Reused training identity for {job}")
    runs = [folder / "runs" / job_id(job) for folder in folders]
    samples = defaultdict(dict)
    for row in draws:
        samples[row["sample_key"]][int(row["repeat"])] = row
    repeats = cfg["evaluation"]["repeats"]
    with np.load(runs[0] / "draws.npz") as a, np.load(runs[1] / "draws.npz") as b:
        if set(samples) != set(b.files) or not samples.keys() <= set(a.files):
            raise ValueError(f"Different sample keys for {job}")
        for key, rounds in samples.items():
            ids = a[key]
            if ids.shape != (2, repeats, cfg["cells"]) or not np.array_equal(ids, b[key]):
                raise ValueError(f"Different cell IDs for {key} in {job}")
            if len(rounds) != repeats or any(
                hashlib.sha256(ids[:, r].tobytes()).hexdigest() != row["draw_hash"]
                or (row["line"], row["condition"]) != (rounds[0]["line"], rounds[0]["condition"])
                for r, row in rounds.items()
            ):
                raise ValueError(f"Invalid draw hashes or labels for {key} in {job}")

    refs = [run / "references.npz" for run in runs]
    audit = reference_check(*refs)
    shape = (repeats, cfg["evaluation"]["reference"]["repeats"], 2)
    with np.load(refs[0]) as a, np.load(refs[1]) as b:
        if len(a.files) != 2 * len(samples) or len(draws) != repeats * len(samples):
            raise ValueError(f"Unexpected reference count for {job}")
        for key, rounds in samples.items():
            name = f"{key}_sw2"
            x, y = a[name], b[name]
            if (
                x.shape != shape
                or min(x.min(), y.min()) < 0
                or not np.allclose(y, x, rtol=1e-5, atol=2e-6)
            ):
                raise ValueError(f"Different reference distances for {key} in {job}")
            real[rounds[0]["line"]].append(np.stack([x.mean(axis=0), y.mean(axis=0)]))
    return {
        **audit,
        "paired_draws": len(draws),
        "data_id": records[0]["data_id"],
        **{
            f"{m}_weights_sha256": r["fit"]["weights_sha256"]
            for m, r in zip(MODELS, records, strict=True)
        },
    }


def comparison(folders, draws, real, ev):
    by_seed = group_average(draws, ["line", "condition", "seed"], FIELDS)
    by_condition = group_average(by_seed, ["line", "condition"], FIELDS)
    lines = group_average(by_condition, ["line"], FIELDS)
    overall = {"line": "overall", **group_average(lines, [], FIELDS)[0]}
    # Each condition has all training seeds. Weight cell lines equally.
    references = np.mean([np.mean(values, axis=0) for values in real.values()], axis=0)
    for row in [*lines, overall]:
        for model, folder, ref in zip(MODELS, folders, references, strict=True):
            means = [row[f"{model}_{key}"] for key in METRICS]
            row[f"{model}_t_model"] = max(means)
            row[f"{model}_tau"] = row[f"{model}_supported"] = None
            if row is overall:
                result = threshold(means, ref, ev["reference"]["quantile"])
                saved = json.loads((folder / "summary/summary.json").read_text())["sw2"]
                if any(
                    not np.isclose(v, saved[k], rtol=1e-12, atol=1e-12) for k, v in result.items()
                ):
                    raise ValueError(f"Recomputed decision disagrees with {folder}")
                for key in ("tau", "supported"):
                    row[f"{model}_{key}"] = saved[key]
        for key in (*METRICS, "t_model"):
            row[f"delta_{key}"] = row[f"exp_010_{key}"] - row[f"exp_002_{key}"]
    return [*lines, overall]


def compare(root=Path("outputs"), dest=None, *, check_data_only=False):
    folders = [root / name for name in MODELS]
    cfg, manifest = check_data(folders)
    if check_data_only:
        return
    jobs = set(itertools.product(cfg["cases"], cfg["seeds"], cfg["methods"]))
    records = [training(f, manifest["data_id"], jobs, cfg) for f in folders]
    draws = list(paired_draws(folders, manifest, jobs, cfg))
    by_job, real = defaultdict(list), defaultdict(list)
    for row in draws:
        by_job[row["case"], int(row["seed"]), "pop"].append(row)
    checks = [
        check_run(folders, job, [r[job] for r in records], by_job[job], cfg, real)
        for job in sorted(jobs)
    ]
    summary = comparison(folders, draws, real, cfg["evaluation"])
    dest = dest or folders[1] / "analysis"
    save(dest, "comparison.csv", summary)
    save(dest, "checks.csv", checks)
    save(dest, "paired_draws.csv", draws)
    print(f"Verified {len(checks)} job pairs and {len(draws)} paired draws in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--dest", type=Path, help="directory for the three comparison tables")
    parser.add_argument("--check-data-only", action="store_true", help="audit prepared data only")
    args = parser.parse_args()
    compare(args.root, args.dest, check_data_only=args.check_data_only)
