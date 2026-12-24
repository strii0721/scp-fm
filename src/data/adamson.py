"""Adamson single-cell data and the five condition splits released by biolord."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from src.data.pop_partitions import grouped_rows
from src.preprocess.pop_fm_preprocess import checksum

_VERSION = "adamson-biolord-1"
_FILES = ("x.npy", "index.npz")


@dataclass(frozen=True)
class AdamsonSplit:
    x: np.ndarray
    train: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    eval_genes: (
        np.ndarray
    )  # Rows correspond to sorted(test); columns follow the DE ranking.
    fingerprint: str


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


def _fold(obs, split, labels, markers, cfg):
    # biolord renames GEARS val to test and GEARS test to ood.
    roles = _strings(obs[f"split{split}"])
    subgroup = _strings(obs[f"subgroup{split}"])
    if (
        roles.shape != labels.shape
        or set(roles) != {"train", "test", "ood"}
        or not np.array_equal(
            subgroup, np.where(roles == "ood", "unseen_single", "Train/Val")
        )
    ):
        raise ValueError(f"Invalid split or subgroup in Adamson split {split}")
    train, valid, test = [set(labels[roles == k]) for k in ("train", "test", "ood")]
    if (
        train & valid
        or train & test
        or valid & test
        or "control" not in train
        or len(train) < 2
        or len(test) != cfg["test_conditions"]
    ):
        raise ValueError(f"Wrong or overlapping Adamson conditions in split {split}")
    return {
        "train": sorted(train),
        "valid": sorted(valid),
        "test": sorted(test),
        "markers": {label: markers[label] for label in sorted(test)},
    }


def _metadata(data, cfg):
    obs = data["obs"]
    cells = _index(obs, cfg["n_obs"])
    genes = _index(data["var"], cfg["n_vars"])
    labels = _strings(obs["condition"])
    names = _strings(obs["condition_name"])
    if (
        labels.shape != cells.shape
        or names.shape != cells.shape
        or not np.array_equal(labels == "ctrl", obs["control"][:])
    ):
        raise ValueError("Invalid Adamson condition metadata")
    labels = np.where(labels == "ctrl", "control", labels).astype(str)
    pairs = set(zip(labels.tolist(), names, strict=True))
    if len(pairs) != len(set(labels)) or len(pairs) != len(set(names)):
        raise ValueError("Ambiguous Adamson condition names")

    # The H5AD stores DE genes by Ensembl ID, not by gene symbol.
    columns = {gene: i for i, gene in enumerate(genes)}
    de = data["uns"][cfg["de_key"]]
    markers = {}
    for label, name in pairs:
        if label == "control":
            continue
        if not label.endswith("+ctrl") or label.count("+") != 1 or name not in de:
            raise ValueError(f"Invalid single perturbation or missing markers: {label}")
        ids = _strings(de[name])
        if (
            ids.shape != (cfg["n_de"],)
            or len(set(ids)) != len(ids)
            or not set(ids).issubset(columns)
        ):
            raise ValueError(f"Invalid Adamson DE genes for {label}")
        markers[label] = [columns[g] for g in ids]

    splits = cfg["splits"]
    if not splits or len(set(splits)) != len(splits):
        raise ValueError("Expected distinct Adamson split IDs")
    folds = {str(i): _fold(obs, i, labels, markers, cfg) for i in splits}
    return {"cells": cells, "genes": genes, "labels": labels}, folds


def _write_matrix(path, x, shape):
    """Copy the supplied expression values without re-normalizing or reordering."""
    if x.attrs.get("encoding-type") != "csr_matrix" or tuple(x.attrs["shape"]) != shape:
        raise ValueError(
            "Expected Adamson CSR expression matrix in original dimensions"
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
        raise ValueError("Invalid Adamson CSR offsets")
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
            raise ValueError("Non-finite Adamson expression")
    dest.flush()


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def prepare(archive: Path, root: Path, cfg: dict) -> None:
    """Atomically publish a single expression matrix shared by all splits and losses."""
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "adamson"
    if dest.exists():
        load_split(root, cfg["splits"][0], cfg)
        return
    if checksum(archive) != cfg["sha256"]:
        raise ValueError("Adamson H5AD checksum mismatch")
    with tempfile.TemporaryDirectory(prefix=".adamson-", dir=root) as tmp:
        path = Path(tmp)
        with h5py.File(archive, "r") as data:
            index, folds = _metadata(data, cfg)
            _write_matrix(path / "x.npy", data["X"], (cfg["n_obs"], cfg["n_vars"]))
        np.savez(path / "index.npz", **index)
        manifest = {
            "version": _VERSION,
            "config": cfg,
            "folds": folds,
            "files": {name: checksum(path / name) for name in _FILES},
        }
        manifest["sha256"] = _digest(manifest)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
        path.rename(dest)


@lru_cache(maxsize=8)
def _verify(path: Path, size: int, ctime_ns: int, expected: str):
    if checksum(path) != expected:
        raise ValueError(f"Adamson cache checksum mismatch: {path}")


def load_split(root: Path, split: int, cfg: dict) -> AdamsonSplit:
    path = root / "adamson"
    manifest = json.loads((path / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    if (
        digest != _digest(manifest)
        or manifest["version"] != _VERSION
        or manifest["config"] != cfg
        or split not in cfg["splits"]
    ):
        raise ValueError("Incompatible Adamson cache, configuration or split")
    for name in _FILES:
        stat = (path / name).stat()
        _verify(path / name, stat.st_size, stat.st_ctime_ns, manifest["files"][name])
    x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "index.npz", allow_pickle=False) as index:
        labels = index["labels"]
        if x.dtype != np.float32 or x.shape != (len(labels), len(index["genes"])):
            raise ValueError("Invalid Adamson matrix shape or dtype")
    fold = manifest["folds"][str(split)]
    return AdamsonSplit(
        x=x,
        train=grouped_rows(labels, np.isin(labels, fold["train"])),
        valid=grouped_rows(labels, np.isin(labels, fold["valid"])),
        test=grouped_rows(labels, np.isin(labels, fold["test"])),
        eval_genes=np.asarray(
            [fold["markers"][k] for k in fold["test"]], dtype=np.int64
        ),
        fingerprint=_digest({"dataset": digest, "split": split}),
    )
