"""Load the published scBIG partitions in their original expression space."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from src.data.perturbseq import _digest, _index, _strings, _verify
from src.data.pop_partitions import grouped_rows
from src.preprocess.pop_fm_preprocess import checksum

_VERSION = "scbig-1"
_ROLES = ("train", "val", "test")
_GROUPS = {
    "additive": {2: "additive"},
    "holdout": {1: "single", 2: "double"},
    "rpe1": {1: "rpe1"},
}


@dataclass(frozen=True)
class ScbigSplit:
    x: np.ndarray
    train: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    eval_genes: np.ndarray
    fingerprint: str
    groups: dict[str, str]
    genes: np.ndarray
    control: np.ndarray


def _specs(cfg):
    datasets = cfg["datasets"]
    names = [spec["name"] for spec in datasets]
    if (
        cfg["protocol"] != "scbig"
        or not names
        or not set(names).issubset(_GROUPS)
        or len(set(names)) != len(names)
        or cfg["splits"] != list(range(1, len(names) + 1))
    ):
        raise ValueError("Incompatible scBIG splits")
    return dict(zip(cfg["splits"], datasets, strict=True))


def _metadata(data, spec, role):
    obs = data["obs"]
    cells = _index(obs, spec[role]["cells"])
    genes = _index(data["var"], spec["n_genes"])
    labels = _strings(obs["condition"]).astype(str)
    nperts, control = obs["nperts"][:], obs["is_control"][:]
    p1, p2 = (_strings(obs[k]) for k in ("pert1", "pert2"))
    if (
        any(a.shape != cells.shape for a in (labels, nperts, control, p1, p2))
        or not np.array_equal(labels == "control", control)
        or not np.array_equal(nperts == 0, control)
        or int(control.sum()) != (spec["control_cells"] if role == "train" else 0)
    ):
        raise ValueError("Invalid scBIG controls or observation metadata")
    conditions, counts = np.unique(labels, return_counts=True)
    annotations = set(zip(labels, nperts, p1, p2, strict=True))
    if (
        len(conditions) != spec[role]["conditions"]
        or len(annotations) != len(conditions)
        or not len(conditions)
        or (role != "test" and counts.min() < 2)
    ):
        raise ValueError("Invalid scBIG condition counts or inconsistent annotations")
    groups = {}
    for label, n, a, b in annotations:
        targets = {a, b} - {"ctrl"}
        expected = set() if label == "control" else set(label.split("_")) - {"ctrl"}
        if "" in expected or len(targets) != n or targets != expected:
            raise ValueError(f"Inconsistent scBIG target genes for {label}")
        if role == "test":
            mapping = _GROUPS[spec["name"]]
            if n not in mapping:
                raise ValueError(f"Unexpected scBIG test condition {label}")
            groups[str(label)] = mapping[n]
    if role == "test" and Counter(groups.values()) != spec["test_groups"]:
        raise ValueError("Unexpected scBIG test groups")
    return cells, genes, labels, groups


def _copy_x(x, dest):
    """Only X is used. Some releases store dense X, others CSR plus a counts layer."""
    rows, cols = dest.shape
    sparse = isinstance(x, h5py.Group)
    if sparse:
        if (
            x.attrs.get("encoding-type") != "csr_matrix"
            or tuple(x.attrs["shape"]) != dest.shape
        ):
            raise ValueError("Unexpected scBIG sparse matrix")
        ptr, values, indices = x["indptr"][:], x["data"], x["indices"]
        if (
            ptr.shape != (rows + 1,)
            or ptr[0] != 0
            or ptr[-1] != len(values)
            or len(values) != len(indices)
            or np.any(ptr[1:] < ptr[:-1])
        ):
            raise ValueError("Invalid scBIG CSR offsets")
    elif x.shape != dest.shape:
        raise ValueError("Unexpected scBIG dense matrix")
    for start in range(0, rows, 1024):
        stop = min(rows, start + 1024)
        block = dest[start:stop]
        if sparse:
            s = slice(ptr[start], ptr[stop])
            source = csr_matrix(
                (
                    values[s].astype(np.float32, copy=False),
                    indices[s],
                    ptr[start : stop + 1] - ptr[start],
                ),
                shape=(len(block), cols),
            )
            source.check_format(full_check=True)
            source.toarray(out=block)
        else:
            x.read_direct(block, source_sel=np.s_[start:stop, :])
        if not np.isfinite(block).all() or np.any(block < 0):
            raise ValueError("Invalid scBIG log-expression values")


def _shape(spec):
    return (sum(spec[k]["cells"] for k in _ROLES), spec["n_genes"])


def _prepare_split(archive, path, spec):
    path.mkdir()
    x = np.lib.format.open_memmap(
        path / "x.npy", mode="w+", dtype=np.float32, shape=_shape(spec)
    )
    cells, labels, groups = [], [], {}
    genes = None
    start = 0
    for role in _ROLES:
        filename = archive / spec[role]["file"]
        if checksum(filename) != spec[role]["sha256"]:
            raise ValueError(f"scBIG checksum mismatch: {filename}")
        with h5py.File(filename, "r") as data:
            ids, names, conditions, group = _metadata(data, spec, role)
            if genes is not None and not np.array_equal(genes, names):
                raise ValueError("scBIG gene order differs across files")
            genes = names
            cells.append(ids)
            labels.append(conditions)
            groups.update(group)
            stop = start + len(ids)
            _copy_x(data["X"], x[start:stop])
            start = stop
    x.flush()
    ids, conditions = np.concatenate(cells), np.concatenate(labels)
    if len(set(ids)) != len(ids) or len(set(conditions)) != sum(
        spec[k]["conditions"] for k in _ROLES
    ):
        raise ValueError("Overlapping scBIG cells or conditions across files")
    np.savez(path / "index.npz", cells=ids, genes=genes, labels=conditions)
    manifest = {
        "version": _VERSION,
        "config": spec,
        "groups": groups,
        "files": {k: checksum(path / k) for k in ("x.npy", "index.npz")},
    }
    manifest["sha256"] = _digest(manifest)
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def prepare(archive: Path, root: Path, cfg: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    specs = _specs(cfg)
    dest = root / "scbig"
    if dest.exists():
        for split in specs:
            load_split(root, split, cfg)
        return
    with tempfile.TemporaryDirectory(prefix=".scbig-", dir=root) as tmp:
        path = Path(tmp)
        for split, spec in specs.items():
            _prepare_split(archive, path / f"split_{split}", spec)
        path.rename(dest)


def load_split(root: Path, split: int, cfg: dict) -> ScbigSplit:
    specs = _specs(cfg)
    if split not in specs:
        raise ValueError("Unknown scBIG split")
    spec = specs[split]
    path = root / "scbig" / f"split_{split}"
    manifest = json.loads((path / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    if (
        digest != _digest(manifest)
        or manifest["version"] != _VERSION
        or manifest["config"] != spec
    ):
        raise ValueError("Incompatible scBIG cache or split configuration")
    for k in ("x.npy", "index.npz"):
        f = path / k
        stat = f.stat()
        _verify(f, stat.st_size, stat.st_ctime_ns, manifest["files"][k])
    x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "index.npz", allow_pickle=False) as index:
        labels, genes = index["labels"], index["genes"]
    if (
        x.shape != _shape(spec)
        or x.dtype != np.float32
        or x.shape != (len(labels), len(genes))
    ):
        raise ValueError("Incompatible scBIG expression matrix")
    roles = np.repeat(np.arange(3), [spec[k]["cells"] for k in _ROLES])
    train, valid, test = (grouped_rows(labels, roles == i) for i in range(3))
    return ScbigSplit(
        x=x,
        train=train,
        valid=valid,
        test=test,
        eval_genes=np.arange(len(genes)),
        fingerprint=digest,
        groups=manifest["groups"],
        genes=genes,
        control=train["control"],
    )
