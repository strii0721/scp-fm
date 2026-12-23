"""Model-independent reconstruction inputs shared across Pop-FM experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def draw_settings(cfg, dataset_id):
    spec = cfg["shared"]
    seeds = spec["seeds"]
    n, rounds = cfg["cells"], cfg["evaluation"]["reconstruction_rounds"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or spec["bootstrap_stream"] == spec["noise_stream"]
    ):
        raise ValueError("Expected unique seeds and distinct streams")
    if (
        not 2 <= n <= 256
        or spec["replicates"] < 1
        or not 1 <= rounds <= cfg["evaluation"]["rounds"]
    ):
        raise ValueError("Invalid cell, replicate or round count")
    return {
        "schema": "pop-fm/reconstruction-draws/1",
        "dataset_id": dataset_id,
        "test_seed": cfg["evaluation"]["seed"],
        "rounds": rounds,
        "cells": n,
        "genes": cfg["preprocess"]["expected_genes"],
        "rng": "numpy.PCG64(test_seed, training_seed, line_index, condition_index, round_index, stream)",
        "axes": {
            "input_ids": ["condition", "round", "cell"],
            "positions": ["condition", "round", "seed", "replicate", "cell"],
            "noise": ["condition", "round", "seed", "cell", "gene"],
        },
        **{
            k: spec[k]
            for k in (
                "seeds",
                "replicates",
                "noise_stream",
                "bootstrap_stream",
                "noise_experiments",
                "reference_experiments",
            )
        },
    }


def random_batch(spec, li, ci, r, seed):
    """Indices are zero based. Changing B does not change the starting noise."""

    def rng(stream):
        return np.random.Generator(
            np.random.PCG64([spec["test_seed"], seed, li, ci, r, stream])
        )

    n = spec["cells"]
    return (
        rng(spec["bootstrap_stream"]).integers(
            0, n, size=(spec["replicates"], n), dtype=np.uint8
        ),
        rng(spec["noise_stream"]).standard_normal((n, spec["genes"]), dtype=np.float32),
    )


def write_line(path, draws, spec, li):
    """Stream one line to disk without materializing X* expression matrices."""
    path.mkdir()
    conditions = sorted(draws)
    ids = np.stack([draws[k][0, : spec["rounds"]] for k in conditions])
    prefix = (len(conditions), spec["rounds"], len(spec["seeds"]))
    n = spec["cells"]
    if (
        ids.shape != (*prefix[:2], n)
        or not (np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all()
    ):
        raise ValueError("Expected complete batches of distinct input cells")
    np.save(path / "input_ids.npy", ids)
    positions = np.lib.format.open_memmap(
        path / "positions.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(*prefix, spec["replicates"], n),
    )
    noise = np.lib.format.open_memmap(
        path / "noise.npy",
        mode="w+",
        dtype=np.float32,
        shape=(*prefix, n, spec["genes"]),
    )
    for ci, r, si in np.ndindex(prefix):
        positions[ci, r, si], noise[ci, r, si] = random_batch(
            spec, li, ci, r, spec["seeds"][si]
        )
    positions.flush()
    noise.flush()
    return conditions


@dataclass(frozen=True)
class SharedDraws:
    """Memory-mapped, read-only arrays for one line. Index noise by training seed."""

    conditions: tuple[str, ...]
    seeds: tuple[int, ...]
    input_ids: np.ndarray
    positions: np.ndarray
    noise: np.ndarray

    @classmethod
    def load(cls, folder: Path, manifest: dict, line: str):
        arrays = [
            np.load(folder / line / f"{key}.npy", mmap_mode="r")
            for key in ("input_ids", "positions", "noise")
        ]
        return cls(
            tuple(manifest["conditions"][line]), tuple(manifest["seeds"]), *arrays
        )

    def batch(self, condition, round_index, seed):
        """Return raw row IDs, bootstrap positions and noise for one input and seed."""
        ci, si = self.conditions.index(condition), self.seeds.index(seed)
        if not 0 <= round_index < self.input_ids.shape[1]:
            raise IndexError(round_index)
        return (
            self.input_ids[ci, round_index],
            self.positions[ci, round_index, si],
            self.noise[ci, round_index, si],
        )
