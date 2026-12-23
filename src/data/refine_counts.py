"""Read the raw-row-ordered count cache for the fixed Pop-FM split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.cli.preprocess import digest
from src.preprocess.pop_fm_preprocess import checksum
from src.preprocess.transforms import cp10k_log1p


def _open(cfg, entry):
    # The historical cache's data_id includes its old split. A split does not
    # change the count rows. Pin the count artifacts, then check the actual
    # normalized expression against the new dataset once before training.
    spec = cfg["preprocess"]
    variant = cfg["variant"]
    directory = Path(spec["output_root"]) / variant.get("count_cache", "counts")
    index = json.loads((directory / "counts.json").read_text())
    identity = index.pop("counts_id")
    if (
        index["version"] != 1
        or identity != digest(index)
        or identity != variant["counts_id"]
    ):
        raise ValueError("Incompatible raw count cache")
    name = entry["name"]
    matches = [item for item in index["datasets"] if item["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one raw count matrix for {name}")
    item = matches[0]
    path = directory / f"{name}.npy"
    data = np.load(path, mmap_mode="r")
    shape = (entry["original_shape"][0], spec["expected_genes"] + 1)
    if (
        data.shape != shape
        or item["shape"] != list(shape)
        or data.dtype.name not in ("uint16", "int32")
        or item["dtype"] != data.dtype.name
        or item["empty_cells"] != 0
        or entry["empty_cells"] != 0
    ):
        raise ValueError(f"Invalid count matrix metadata for {name}")
    return data, item, identity


def load_counts(cfg, entry) -> np.memmap:
    """Open a read-only count matrix after the one-time preflight check."""
    return _open(cfg, entry)[0]


def verify_counts(cfg, entry) -> str:
    """Check both files and compare all reconstructed expression rows once."""
    counts, item, identity = _open(cfg, entry)
    name = entry["name"]
    spec = cfg["preprocess"]
    path = Path(spec["output_root"]) / f"{name}.npy"
    if (
        checksum(Path(counts.filename)) != item["sha256"]
        or checksum(path) != entry["sha256"]
    ):
        raise ValueError(f"Changed raw counts or expression matrix for {name}")
    expression = np.load(path, mmap_mode="r")
    if (
        expression.shape != (len(counts), counts.shape[1] - 1)
        or expression.dtype != np.float32
    ):
        raise ValueError(f"Invalid normalized matrix for {name}")
    step = spec["chunk_size"]
    if step < 1:
        raise ValueError("Expected a positive chunk size")
    for start in range(0, len(counts), step):
        sl = slice(start, start + step)
        rows = counts[sl]
        if rows.min() < 0 or (rows.sum(axis=1, dtype=np.int64) <= 0).any():
            raise ValueError(f"Invalid counts for {name} from row {start}")
        normalized = cp10k_log1p(rows, spec["cp10k_target_sum"])[:, :-1]
        # Account for differences in vectorized log1p across machines without
        # allowing a zero in the input to match any nonzero expression.
        if not np.allclose(
            normalized, expression[sl], rtol=4 * np.finfo(np.float32).eps, atol=0
        ):
            raise ValueError(f"Count/expression mismatch for {name} from row {start}")
    return identity
