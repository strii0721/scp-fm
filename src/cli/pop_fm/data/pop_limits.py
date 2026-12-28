"""Build or audit the nine empirical upper bounds from persisted shared draws."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.data.pop_fm.pop_partitions import PopulationData
from src.data.pop_fm.pop_shared import SharedDraws
from src.evaluation.pop_fm.bootstrap.pop_bootstrap import (
    METRICS,
    line_average,
    reference_limits,
    score_line,
)
from src.preprocess.pop_fm.cache import code_id
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def reference_settings(cfg, draws):
    return {
        "schema": "pop-fm/empirical-reference/1",
        "draws_id": draws["data_id"],
        "dataset_id": draws["dataset_id"],
        "metrics": list(METRICS),
        "quantile": cfg["shared"]["quantile"],
        "replicates": draws["replicates"],
        "axes": ["condition", "round", "seed", "replicate", "metric"],
        "aggregation": ["round", "seed", "condition", "cell_line"],
        "code": code_id(
            "evaluation/pop_fm/bootstrap/pop_bootstrap.py",
            "evaluation/pop_fm/bootstrap/pop_bootstrap_cpu.py",
            "evaluation/pop_fm/bootstrap/pop_bootstrap_gpu.py",
            "evaluation/pop_fm/pop_fm_eval.py",
            "evaluation/pop_fm/metrics/pop_mmd.py",
            "evaluation/pop_fm/metrics/pop_w2.py",
            "evaluation/pop_fm/pop_reference.py",
        ),
    }


def line_inputs(root, entry, draws):
    name = entry["name"]
    data = PopulationData.load(root, entry)
    inputs = SharedDraws.load(root / "shared" / "draws", draws, name)
    expected_ids = np.stack(
        [data.draws[k][0, : draws["rounds"]] for k in sorted(data.draws)]
    )
    if tuple(sorted(data.draws)) != inputs.conditions or not np.array_equal(
        inputs.input_ids, expected_ids
    ):
        raise ValueError(f"Input identity mismatch in {name}")
    c, r, n = expected_ids.shape
    prefix = (c, r, len(draws["seeds"]))
    if (
        inputs.positions.shape != (*prefix, draws["replicates"], n)
        or inputs.positions.dtype != np.uint8
        or inputs.positions.max() >= n
        or inputs.noise.shape != (*prefix, n, draws["genes"])
        or inputs.noise.dtype != np.float32
    ):
        raise ValueError(f"Invalid draws in {name}")
    return inputs, data.statistics


def write_limits(path, root, dataset, draws, cfg, device):
    spec = cfg["shared"]
    workers = spec["workers"]
    means = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("forkserver")
    ) as pool:
        for entry in dataset["datasets"]:
            name = entry["name"]
            print(f"Checking {name} matrix and input IDs", flush=True)
            inputs, stats = line_inputs(root, entry, draws)
            matrix_path = Path(cfg["preprocess"]["output_root"]) / f"{name}.npy"
            if checksum(matrix_path) != entry["sha256"]:
                raise ValueError(f"Changed matrix: {matrix_path}")
            matrix = np.load(matrix_path, mmap_mode="r")
            scores, valid = score_line(
                matrix,
                inputs,
                stats,
                pool,
                workers=workers,
                device=device,
                batch_size=spec["batch_size"],
            )
            means.append(line_average(scores, valid))
            directory = path / name
            directory.mkdir()
            np.save(directory / "scores.npy", scores)
            # Effective pairs are the upper triangle of this per-X gene subset.
            np.save(directory / "valid_genes.npy", valid)
            print(
                f"{name}: {scores.shape}, min eligible genes {valid.sum(-1).min()}",
                flush=True,
            )
    aggregates, tau = reference_limits(means, spec["quantile"])
    header = ",".join(METRICS)
    for filename, rows in (("replicates.csv", aggregates), ("tau.csv", tau[None])):
        np.savetxt(
            path / filename,
            rows,
            delimiter=",",
            header=header,
            comments="",
            fmt="%.17g",
        )
    print(dict(zip(METRICS, tau.tolist(), strict=True)), flush=True)


def audit(folder, root, dataset, draws, spec):
    means = []
    for entry in dataset["datasets"]:
        directory = folder / entry["name"]
        inputs, stats = line_inputs(root, entry, draws)
        scores = np.load(directory / "scores.npy", mmap_mode="r")
        valid = np.load(directory / "valid_genes.npy", mmap_mode="r")
        if scores.shape != (
            *inputs.positions.shape[:-1],
            len(METRICS),
        ) or valid.shape != (*inputs.input_ids.shape[:2], len(stats["selected"])):
            raise ValueError(f"Invalid reference arrays in {directory}")
        means.append(line_average(scores, valid))
    rows, tau = reference_limits(means, spec["quantile"])
    for filename, expected in (("replicates.csv", rows), ("tau.csv", tau[None])):
        file = folder / filename
        with file.open() as stream:
            if stream.readline().strip().split(",") != list(METRICS):
                raise ValueError(f"Changed metric order in {file}")
            np.testing.assert_allclose(
                np.loadtxt(stream, delimiter=",", ndmin=2),
                expected,
                rtol=1e-13,
                atol=1e-15,
            )
