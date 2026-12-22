"""Rebuild and verify paired scoring inputs using archived, read-only observations."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.cli.preprocess import digest, read_manifest
from src.preprocess.pop_fm_preprocess import checksum
from src.preprocess.pop_splits import EVAL, POOL
from src.utils.config import load_config


def output(cfg):
    return Path(cfg["runtime"]["output_root"]) / cfg["runtime"]["exp_name"]


def source(cfg, name):
    return output(cfg).parent / name


def data_dir(cfg):
    return source(cfg, cfg["sources"][0]) / "data"


def run_name(job):
    return f"{job['case']}_pop_{job['seed']}"


def unit(root, job):
    return root / run_name(job) / job["sample_key"]


def atomic_npz(path, **values):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, **values)
    tmp.replace(path)


def check_sources(cfg):
    """Check metadata, archived predictions' input IDs, noise and all reference positions."""
    from src.evaluation.pop_reference import validate_positions

    names = cfg["sources"]
    manifest = read_manifest(data_dir(cfg))
    if manifest["data_id"] != cfg["data_id"] or manifest["cases"] != cfg["cases"]:
        raise ValueError("Unexpected target splits")
    ev = cfg["evaluation"]
    for name in names:
        folder = source(cfg, name) / "data"
        if read_manifest(folder) != manifest:
            raise ValueError(f"Data identity mismatch in {name}")
        for line in manifest["datasets"]:
            path = folder / line["name"]
            files = {"rows": line["row_hash"]}
            files.update(
                {case: record["sha256"] for case, record in line["statistics"].items()}
            )
            for key, sha in files.items():
                if checksum(path / f"{key}.npz") != sha:
                    raise ValueError(f"Changed statistics in {path}/{key}")
    partitions = {}
    for line in manifest["datasets"]:
        with np.load(data_dir(cfg) / line["name"] / "rows.npz") as rows:
            partitions[line["name"]] = rows["labels"], rows["splits"]
    jobs, fits = [], []
    for i, case in enumerate(cfg["cases"]):
        for seed in cfg["seeds"]:
            job = {"case": case, "seed": seed}
            tables, files = [], []
            for name in names:
                folder = source(cfg, name) / "runs" / run_name(job)
                done = json.loads((folder / "done.json").read_text())
                opt = load_config(folder / "config.yaml")
                if (
                    done["job"] != [case, seed, "pop"]
                    or done["data_id"] != cfg["data_id"]
                    or opt["cells"] != cfg["cells"]
                    or opt["runtime"]["exp_name"] != name
                    or any(
                        opt["evaluation"][k] != ev[k]
                        for k in (
                            "seed",
                            "batch_size",
                            "repeats",
                            "directions",
                            "components",
                            "reference",
                        )
                    )
                ):
                    raise ValueError(f"Wrong source protocol: {folder}")
                for fn in ("scores.json", "draws.npz", "references.npz"):
                    if checksum(folder / fn) != done["files"][fn]:
                        raise ValueError(f"Corrupt archive: {folder / fn}")
                scores = json.loads((folder / "scores.json").read_text())
                table = defaultdict(dict)
                for row in scores:
                    if row["condition"] == cfg["preprocess"]["control_label"]:
                        continue
                    group = table[row["sample_key"]]
                    if row["repeat"] in group:
                        raise ValueError(f"Duplicate row in {folder}")
                    group[row["repeat"]] = row
                tables.append(table)
                files.append(folder)
                fits.append(
                    dict(
                        **job,
                        source=name,
                        sha256=done["fit"]["weights_sha256"],
                        revision=done["revision"],
                    )
                )
            if any(set(t) != set(tables[0]) for t in tables):
                raise ValueError("Different test conditions")
            expected = {}
            offset = 0
            for line_index, item in enumerate(manifest["datasets"]):
                labels = sorted(item["reports"][case]["candidates"])
                for k, label in enumerate(labels):
                    if label != cfg["preprocess"]["control_label"]:
                        expected[f"line{line_index}_condition{k}"] = (
                            item["name"],
                            label,
                            offset + k,
                        )
                offset += len(labels)
            if set(expected) != set(tables[0]):
                raise ValueError("Unexpected knockdown identities")
            for key, (line, label, index) in expected.items():
                sample = dict(
                    **job, line=line, condition=label, index=index, sample_key=key
                )
                ids, pos, a = saved_draws(files[0], key)
                labels, splits = partitions[line]
                pools = [
                    np.flatnonzero((labels == label) & (splits[i] == side))
                    for side in (POOL, EVAL)
                ]
                if ids.shape != (2, ev["repeats"], cfg["cells"]):
                    raise ValueError("Wrong input dimensions")
                for pool, sides in zip(pools, ids, strict=True):
                    if not np.isin(sides, pool).all() or np.any(
                        np.diff(np.sort(sides)) == 0
                    ):
                        raise ValueError("Invalid archived cell indices")
                validate_positions(pos, pools, ids, ev["reference"]["repeats"])
                for folder, table in zip(files, tables, strict=True):
                    if folder != files[0]:
                        other, positions, sw = saved_draws(folder, key)
                        if (
                            not np.array_equal(ids, other)
                            or not np.array_equal(pos, positions)
                            or not np.allclose(
                                a, sw, rtol=0, atol=cfg["replay"]["reference_atol"]
                            )
                        ):
                            raise ValueError(f"Different samples for {key} in {folder}")
                    if set(table[key]) != set(range(ev["repeats"])):
                        raise ValueError("Missing repeats")
                    for r, row in table[key].items():
                        if (
                            row["line"] != line
                            or row["condition"] != label
                            or row["draw_hash"]
                            != hashlib.sha256(ids[:, r].tobytes()).hexdigest()
                            or row["noise_hash"] != tables[0][key][r]["noise_hash"]
                        ):
                            raise ValueError(f"Unmatched sample in {folder}")
                jobs.append(sample)
            print("Matched", run_name(job), len(expected), "conditions", flush=True)
    return {"jobs": jobs, "fits": fits, "protocol": signature(cfg)}


def signature(cfg):
    return digest(
        {
            **cfg,
            "preprocess": {
                k: v for k, v in cfg["preprocess"].items() if k != "output_root"
            },
        }
    )


def saved_draws(folder, key):
    with (
        np.load(folder / "draws.npz") as draws,
        np.load(folder / "references.npz") as ref,
    ):
        return draws[key], ref[key + "_positions"], ref[key + "_sw2"]


class Inputs:
    """Shared verified memory maps. Indices of the reference draws are local to each pool."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.folder = source(cfg, cfg["sources"][0])
        self.samples = {}
        self.axes = {}
        self.matrix = {}
        self.partitions = {}
        manifest = read_manifest(self.folder / "data")
        if manifest["data_id"] != cfg["data_id"]:
            raise ValueError("Invalid data manifest")
        for entry in manifest["datasets"]:
            line = entry["name"]
            path = Path(cfg["preprocess"]["output_root"]) / (line + ".npy")
            if checksum(path) != entry["sha256"]:
                raise ValueError(f"Invalid matrix {path}")
            self.matrix[line] = np.load(path, mmap_mode="r")
            with np.load(self.folder / "data" / line / "rows.npz") as arrays:
                self.partitions[line] = arrays["labels"], arrays["splits"]

    def get(self, job):
        line, case, label, key = (
            job[k] for k in ("line", "case", "condition", "sample_key")
        )
        i = self.cfg["cases"].index(case)
        if (case, line) not in self.axes:
            with np.load(self.folder / "data" / line / (case + ".npz")) as f:
                self.axes[case, line] = dict(f)
        if (line, label) not in self.samples:
            labels, splits = self.partitions[line]
            a, b = (
                np.flatnonzero((labels == label) & (splits[i] == side))
                for side in (POOL, EVAL)
            )
            self.samples[line, label] = a, b
        a, b = self.samples[line, label]
        ids, pos, real = saved_draws(self.folder / "runs" / run_name(job), key)
        fixed = np.stack(
            [np.searchsorted(a, ids[0]), len(a) + np.searchsorted(b, ids[1])]
        )
        indices = np.concatenate(
            (pos[:, :, 0].astype(np.int64), pos[:, :, 1] + np.int64(len(a))), axis=2
        )
        return (
            self.matrix[line][np.concatenate((a, b))],
            self.axes[case, line],
            fixed,
            indices,
            real,
        )
