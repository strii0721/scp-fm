"""Read archived, target-disjoint tests without changing any draw or bound."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.cli.pop_fm.data.pop_limits import line_inputs, reference_settings
from src.data.pop_fm.pop_partitions import PopulationData
from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def original(cfg):
    spec = cfg["dataset"]
    e = cfg["evaluation"]
    root = Path(spec["root"])
    part = read_manifest(root / "data")
    draws = read_manifest(root / "shared/draws")
    refs = read_manifest(root / "shared/references")
    for d, key in [(part, "partition"), (draws, "draws"), (refs, "references")]:
        if spec[key] != d["data_id"]:
            raise ValueError("Unexpected archive")
    settings = reference_settings({"shared": {"quantile": e["quantile"]}}, draws)
    if (
        any(refs[k] != v for k, v in settings.items())
        or draws["dataset_id"] != part["data_id"]
    ):
        raise ValueError("Changed scores or dataset")
    if (
        draws["cells"],
        draws["genes"],
        draws["seeds"],
        draws["rounds"],
        draws["test_seed"],
    ) != (
        spec["cells"],
        spec["genes"],
        e["seeds"],
        e["reconstruction_rounds"],
        e["seed"],
    ):
        raise ValueError("Different input counts or streams")
    refs_root = root / "shared/references"
    for path in ("tau.csv", "replicates.csv"):
        if checksum(refs_root / path) != refs["files"][path]:
            raise ValueError("Changed reference values")
    with (refs_root / "tau.csv").open() as handle:
        a = list(csv.DictReader(handle))
    if len(a) != 1 or tuple(a[0]) != METRICS:
        raise ValueError("Unknown reference columns")
    tau = np.array([float(a[0][key]) for key in METRICS])
    return part, draws, refs, tau


def line_data(cfg, li):
    spec = cfg["dataset"]
    root = Path(spec["root"])
    part, draws, refs, _ = original(cfg)
    item = part["datasets"][li]
    name = item["name"]
    pop = PopulationData.load(root, item)
    if len(pop.test) != spec["conditions"][li]:
        raise ValueError("Wrong test size")
    if set(pop.test) & (set(pop.fit) | set(pop.validation)):
        raise ValueError("Shared targets")
    inputs, stats = line_inputs(root, item, draws)
    for kind, d, f in [
        ("draws", draws, "input_ids.npy"),
        ("references", refs, "valid_genes.npy"),
    ]:
        key = f"{name}/{f}"
        if checksum(root / "shared" / kind / key) != d["files"][key]:
            raise ValueError("Changed inputs")
    eligible = np.load(
        root / "shared/references" / name / "valid_genes.npy", allow_pickle=False
    )
    path = Path(spec["matrices"]) / f"{name}.npy"
    if checksum(path) != item["sha256"]:
        raise ValueError("Wrong expression archive")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.shape[1] != len(part["genes"]) or x.dtype != np.float32:
        raise ValueError("Invalid matrix")
    for key, pair in pop.draws.items():
        if not np.isin(pair, pop.test[key]).all():
            raise ValueError("Draws outside target")
        if (
            np.diff(
                np.sort(pair.transpose(1, 0, 2).reshape(pair.shape[1], -1), axis=-1),
                axis=1,
            )
            == 0
        ).any():
            raise ValueError("Paired draws overlap")
    return SimpleNamespace(
        x=x,
        name=name,
        genes=part["genes"],
        pools=pop.fit,
        pairs=pop.draws,
        labels=list(inputs.conditions),
        inputs=inputs,
        eligible=eligible,
        stats=stats,
    )
