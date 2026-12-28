"""Pop-FM: train from memory-mapped cells, read test pools only for final scoring."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.preprocess.pop_fm.pop_splits import EVAL, POOL, TRAIN, VAL


@lru_cache(maxsize=6)
def verified_matrix(path, size, mtime, expected):
    if checksum(path) != expected:
        raise ValueError(f"Expression cache checksum mismatch: {path}")
    return np.load(path, mmap_mode="r")


def sample_rows(pool, n, rng):
    if len(pool) < n:
        raise ValueError(f"Cannot draw {n} cells from {len(pool)} rows")
    return rng.choice(pool, size=n, replace=False)


class CellLine:
    def __init__(self, entry, metadata, spec, case, split_id, gene_dim):
        self.name = entry["name"]
        self.control = spec["control_label"]
        self.threshold = spec["target_min_cells"]
        path = Path(spec["output_root"]) / (self.name + ".npy")
        stat = path.stat()
        self.x = verified_matrix(path, stat.st_size, stat.st_mtime_ns, entry["sha256"])
        directory = metadata / self.name
        rows = directory / "rows.npz"
        if checksum(rows) != entry["row_hash"]:
            raise ValueError(f"Row index checksum mismatch for {self.name}")
        with np.load(rows) as archive:
            labels, split = archive["labels"], archive["splits"][split_id]
        if self.x.shape != (len(labels), gene_dim):
            raise ValueError("Incorrect row or feature count")
        self.stats_path = directory / f"{case}.npz"
        if checksum(self.stats_path) != entry["statistics"][case]["sha256"]:
            raise ValueError("Train-only statistics mismatch")
        self.train, self.valid, self.test = [], {}, {}
        order = np.argsort(labels, kind="stable")
        targets, starts, sizes = np.unique(labels[order], return_index=True, return_counts=True)
        for t, pos, count in zip(targets, starts, sizes):
            ids = order[pos : pos + count]
            code = split[ids]
            tr = ids[code == TRAIN]
            if len(tr):
                self.train.append(tr)
            if count < self.threshold:
                continue
            val = ids[code == VAL]
            if len(val):
                self.valid[str(t)] = val
            if t != self.control and (code == POOL).any():
                self.test[str(t)] = (ids[code == POOL], ids[code == EVAL])
        self.validation = list(self.valid.values())
        audit = entry["reports"][case]
        assert len(self.train) == audit["training_conditions"]
        assert len(self.validation) == audit["validation_conditions"] > 0
        assert set(self.test) == set(audit["candidates"]) - {self.control}


class RealData:
    def __init__(self, cfg, case):
        runtime, spec = cfg["runtime"], cfg["preprocess"]
        metadata = Path(runtime["output_root"]) / runtime["exp_name"] / "data"
        manifest = json.loads((metadata / "manifest.json").read_text())
        self.data_id = manifest["data_id"]
        self.cells = cfg["cells"]
        self.case = case
        self.gene_dim = len(manifest["genes"])
        self.case_index = manifest["cases"].index(case)
        self.lines = [
            CellLine(entry, metadata, spec, case, self.case_index, self.gene_dim)
            for entry in manifest["datasets"]
        ]

    def batch(self, split, batch_size, rng):
        """Select cell line uniformly, then condition uniformly within that line."""
        if split not in ("train", "validation"):
            raise ValueError(split)
        result = np.empty((batch_size, self.cells, self.gene_dim), dtype=np.float32)
        for out in result:
            line = self.lines[rng.integers(len(self.lines))]
            groups = getattr(line, split)
            pool = groups[rng.integers(len(groups))]
            ids = sample_rows(pool, self.cells, rng)
            np.take(line.x, ids, axis=0, out=out, mode="clip")
        return result


def sample_pair(pools, n, repeats, stream):
    """Separate random streams keep both pools' prefixes stable across repeat counts."""
    left, right = pools
    if any(len(np.unique(p)) != len(p) or len(p) < n for p in pools):
        raise ValueError("Need enough unique cells in each held-out pool")
    if np.intersect1d(left, right).size:
        raise ValueError("Input and evaluation pools overlap")
    ids = np.empty((2, repeats, n), dtype=np.int64)
    for side, pool in enumerate((left, right)):
        rng = np.random.default_rng([*stream, side])
        for r in range(repeats):
            ids[side, r] = rng.choice(pool, n, replace=False)
    return ids


def sampling_plan(data, cfg):
    """Yield knockdowns only, keeping the original cell, noise and reference streams."""
    ev = cfg["evaluation"]
    control = cfg["preprocess"]["control_label"]
    offset = 0
    for li, line in enumerate(data.lines):
        # Reserve the legacy control index without drawing any control cells.
        labels = sorted(set(line.test) | {control})
        for j, label in enumerate(labels):
            if label == control:
                continue
            stream = [ev["seed"], data.case_index, li, j]
            ids = sample_pair(line.test[label], cfg["cells"], ev["repeats"], stream)
            yield offset + j, line, label, f"line{li}_condition{j}", ids
        offset += len(labels)
