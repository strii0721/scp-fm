"""Read the original Perturb-seq H5AD axes and matrix without re-normalization."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def _strings(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:]
    categories, codes = node["categories"].asstr()[:], node["codes"][:]
    if np.any(codes < 0) or np.any(codes >= len(categories)):
        raise ValueError(f"Invalid categorical codes in {node.name}")
    return categories[codes]


def _index(group, count):
    values = _strings(group[group.attrs["_index"]])
    if values.shape != (count,) or len(set(values)) != count or "" in values:
        raise ValueError(f"Invalid or duplicate IDs in {group.name}")
    return values.astype(str)


def _write_matrix(path, x, shape):
    """Copy the supplied expression values without re-normalizing or reordering."""
    if x.attrs.get("encoding-type") != "csr_matrix" or tuple(x.attrs["shape"]) != shape:
        raise ValueError(
            "Expected Perturb-seq CSR expression matrix in original dimensions"
        )
    dest = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    pointers = x["indptr"][:]
    values, cols = x["data"], x["indices"]
    if (
        len(pointers) != shape[0] + 1
        or pointers[0] != 0
        or pointers[-1] != len(values)
        or len(cols) != len(values)
        or np.any(np.diff(pointers) < 0)
    ):
        raise ValueError("Invalid Perturb-seq CSR offsets")
    for start in range(0, shape[0], 1024):
        stop = min(start + 1024, shape[0])
        span = slice(pointers[start], pointers[stop])
        block = csr_matrix(
            (values[span], cols[span], pointers[start : stop + 1] - pointers[start]),
            shape=(stop - start, shape[1]),
        )
        block.check_format(full_check=True)
        block.toarray(out=dest[start:stop])
        if not np.isfinite(dest[start:stop]).all():
            raise ValueError("Non-finite Perturb-seq expression")
    dest.flush()


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=8)
def _verify(path: Path, size: int, ctime_ns: int, expected: str):
    if checksum(path) != expected:
        raise ValueError(f"Perturb-seq cache checksum mismatch: {path}")
