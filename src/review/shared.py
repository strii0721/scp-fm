"""I/O shared by the epsilon runner and the isolated historical scorer."""

import csv
import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, allow_nan=False, indent=2, default=lambda x: x.item())
        f.write("\n")
    os.replace(f.name, path)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hash_array(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def tag(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def rows(path, records):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


@contextmanager
def guard(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def checked_plan(x, genes, train, valid, test, reference, size):
    """Preserve all original encoder inputs even when scoring caps the reference."""
    if not (train and valid and test) or set(test) != set(reference):
        raise ValueError("Empty split or different reference conditions")
    if set(train) & set(valid) or (set(train) | set(valid)) & set(test):
        raise ValueError("Condition overlap")
    if (
        x.ndim != 2
        or x.shape[1] != len(genes)
        or x.dtype != np.float32
        or len(set(genes)) != len(genes)
    ):
        raise ValueError("Unexpected genes or matrix")
    groups = [ids for part in (train, valid, test) for ids in part.values()]
    ids = np.concatenate(groups)
    if (
        any(not len(a) for a in groups)
        or ids.min() < 0
        or ids.max() >= len(x)
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Invalid, repeated or overlapping rows")
    targets = {}
    for name, idx in sorted(test.items()):
        ref = reference[name]
        if not len(ref) or not np.isin(ref, idx).all():
            raise ValueError("Reference outside the full input")
        m = len(ref) if size == "observed" else size
        if type(m) is not int or m < 1:
            raise ValueError("Invalid output count")
        targets[name] = {"input": len(idx), "reference": len(ref), "output": m}
    return targets


def sample(support, target, seed):
    if support.ndim != 2 or not len(support) or target < 1:
        raise ValueError("Invalid reconstructed population")
    return support[np.random.default_rng(seed).integers(len(support), size=target)]


def mean(rows):
    if not rows:
        raise ValueError("Empty score table")
    if isinstance(rows[0], dict):
        if any(row.keys() != rows[0].keys() for row in rows):
            raise ValueError("Inconsistent metrics")
        return {k: mean([row[k] for row in rows]) for k in rows[0]}
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite score")
    return float(np.mean(rows))
