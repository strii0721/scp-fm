"""Norman 2019 H5AD with the published CellFlow and biolord evaluation protocols."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import train_test_split

from src.data.benchmarks.perturbseq import (
    _digest,
    _index,
    _strings,
    _verify,
    _write_matrix,
)
from src.data.pop_fm.pop_partitions import grouped_rows
from src.preprocess.pop_fm.pop_fm_preprocess import checksum

_VERSION = "norman-biolord-1"


@dataclass(frozen=True)
class NormanBiolordSplit:
    x: np.ndarray
    train: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    eval_genes: np.ndarray
    fingerprint: str
    groups: dict[str, str]
    pca: np.ndarray | None
    heldout_controls: np.ndarray


def _targets(label):
    if label == "control":
        return ()
    parts = label.split("+")
    if len(parts) != 2 or len(set(parts)) != 2 or not all(parts):
        raise ValueError(f"Invalid Norman perturbation: {label}")
    # Both ctrl+gene and gene+ctrl occur. Preserve the exact stored condition ID.
    return tuple(g for g in parts if g != "ctrl")


def _markers(data, labels, genes, cfg):
    names = _strings(data["obs/condition_name"])
    pairs = set(zip(labels, names, strict=True))
    if len(pairs) != len(set(labels)) or len(pairs) != len(set(names)):
        raise ValueError("Ambiguous Norman condition names")
    lookup = {g: i for i, g in enumerate(genes)}
    de = data["uns"][cfg["de_key"]]
    markers = {}
    for label, name in pairs:
        if len(_targets(label)) != 2:
            continue
        if name not in de:
            raise ValueError(f"Missing Norman markers for {label}")
        ids = _strings(de[name])
        if (
            len(ids) != cfg["n_de"]
            or len(set(ids)) != len(ids)
            or not set(ids).issubset(lookup)
        ):
            raise ValueError(f"Invalid Norman DE genes for {label}")
        markers[label] = [lookup[g] for g in ids]
    return markers


def _fold(obs, labels, markers, cfg, idx):
    split = cfg["splits"][idx]
    roles = _strings(obs[f"split{split}"])
    subgroups = _strings(obs[f"subgroup{split}"])
    if set(roles) != {"train", "test", "ood"}:
        raise ValueError(f"Invalid Norman split {split}")
    assignments = set(zip(labels, roles, subgroups, strict=True))
    if len(assignments) != len(set(labels)):
        raise ValueError(f"Overlapping Norman roles or subgroups in split {split}")
    # The biolord file stores GEARS validation as 'test', GEARS test as 'ood'.
    train, valid, test = [set(labels[roles == k]) for k in ("train", "test", "ood")]
    if "control" not in train:
        raise ValueError("Expected controls in the training split")
    targets = {c: _targets(c) for c in train | valid | test}
    singles = {c for c, t in targets.items() if len(t) == 1}

    # CellFlow counts genes seen alone in train. GEARS subgroup labels in
    # this file were assigned before validation was removed from train.
    fit_genes = {targets[c][0] for c in train & singles}
    known_genes = {targets[c][0] for c in (train | valid) & singles}
    biolord = cfg["protocol"] == "biolord"
    if biolord:
        train &= singles | {"control"}
        valid &= singles
        test -= singles
    groups = {}
    by_label = {c: g for c, _, g in assignments}
    for label in sorted(test):
        if label in singles:
            if by_label[label] != "unseen_single":
                raise ValueError(f"Unexpected Norman single subgroup: {label}")
            groups[label] = "S"
            continue
        known = sum(g in known_genes for g in targets[label])
        if by_label[label] != f"combo_seen{known}":
            raise ValueError(f"Unexpected Norman combination subgroup: {label}")
        seen = (
            int(by_label[label][-1])
            if biolord
            else sum(g in fit_genes for g in targets[label])
        )
        groups[label] = f"D{seen}"
    if not valid or len(train) < 2 or len(test) != cfg["test_conditions"][idx]:
        raise ValueError(f"Unexpected Norman condition counts in split {split}")
    return {
        "train": sorted(train),
        "valid": sorted(valid),
        "test": sorted(test),
        "groups": groups,
        "markers": {k: markers[k] for k in groups} if biolord else {},
    }


def _metadata(data, cfg):
    if cfg["protocol"] not in ("biolord", "cellflow"):
        raise ValueError("Unknown Norman protocol")
    splits = cfg["splits"]
    if (
        not splits
        or len(set(splits)) != len(splits)
        or len(cfg["test_conditions"]) != len(splits)
    ):
        raise ValueError("Expected distinct Norman split IDs and matching test counts")
    obs = data["obs"]
    cells = _index(obs, cfg["n_obs"])
    genes = _index(data["var"], cfg["n_vars"])
    labels = _strings(obs["condition"])
    control = obs["control"]
    if isinstance(control, h5py.Group):
        codes = control["codes"][:]
        categories = control["categories"][:]
        if np.any(codes < 0) or np.any(codes >= len(categories)):
            raise ValueError("Invalid control codes")
        flags = categories[codes]
    else:
        flags = control[:]
    if labels.shape != cells.shape or not np.array_equal(labels == "ctrl", flags):
        raise ValueError("Invalid Norman control labels")
    labels = np.where(labels == "ctrl", "control", labels).astype(str)
    if cfg["protocol"] == "cellflow":
        # The official masks keep the original cell order after sampling controls.
        _, heldout = train_test_split(
            np.flatnonzero(labels == "control"),
            test_size=cfg["heldout_controls"],
            random_state=cfg["control_seed"],
            shuffle=True,
        )
        markers = {}
    else:
        heldout = np.empty(0, dtype=np.int64)
        markers = _markers(data, labels, genes, cfg)
    folds = {str(s): _fold(obs, labels, markers, cfg, i) for i, s in enumerate(splits)}
    index = {
        "cells": cells,
        "genes": genes,
        "labels": labels,
        "heldout_controls": np.sort(heldout),
    }
    return index, folds


def _masks(labels, heldout, fold):
    train, valid, test = (np.isin(labels, fold[k]) for k in ("train", "valid", "test"))
    train[heldout] = False
    return train, valid, test


def _pca_rows(index, fold):
    heldout = index["heldout_controls"]
    train, valid, test = _masks(index["labels"], heldout, fold)
    # Only the reference PCA uses both copies of these 500 controls.
    # Validation loss and reconstruction scores use perturbed conditions only.
    valid[heldout] = test[heldout] = True
    return tuple(np.flatnonzero(mask) for mask in (train, valid, test))


def _fit_pca(x, *rows):
    from src.evaluation.benchmarks.cellflow import fit_pca

    return fit_pca(x, *rows)


def prepare(archive: Path, root: Path, cfg: dict) -> None:
    """Create a read-only expression matrix and separate evaluation metadata."""
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "norman_biolord"
    if dest.exists():
        load_split(root, cfg["splits"][0], cfg)
        return
    if checksum(archive) != cfg["sha256"]:
        raise ValueError("Norman H5AD checksum mismatch")
    with tempfile.TemporaryDirectory(prefix=".norman-biolord-", dir=root) as tmp:
        path = Path(tmp)
        with h5py.File(archive, "r") as data:
            index, folds = _metadata(data, cfg)
            _write_matrix(path / "x.npy", data["X"], (cfg["n_obs"], cfg["n_vars"]))
        np.savez(path / "index.npz", **index)
        files = ["x.npy", "index.npz"]
        if cfg["protocol"] == "cellflow":
            x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
            for i, split in enumerate(cfg["splits"]):
                rows = _pca_rows(index, folds[str(split)])
                if (
                    "cellflow_sizes" in cfg
                    and list(map(len, rows)) != cfg["cellflow_sizes"][i]
                ):
                    raise ValueError(f"Cell counts differ from CellFlow split {split}")
                name = f"pca_{split}.npy"
                np.save(path / name, _fit_pca(x, *rows), allow_pickle=False)
                files.append(name)
        manifest = {
            "version": _VERSION,
            "config": cfg,
            "folds": folds,
            "files": {name: checksum(path / name) for name in files},
        }
        manifest["sha256"] = _digest(manifest)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
        path.rename(dest)


def load_split(root: Path, split: int, cfg: dict) -> NormanBiolordSplit:
    path = root / "norman_biolord"
    manifest = json.loads((path / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    if (
        digest != _digest(manifest)
        or manifest["version"] != _VERSION
        or manifest["config"] != cfg
        or split not in cfg["splits"]
    ):
        raise ValueError("Incompatible Norman cache, configuration or split")
    for name, expected in manifest["files"].items():
        f = path / name
        stat = f.stat()
        _verify(f, stat.st_size, stat.st_ctime_ns, expected)
    x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "index.npz", allow_pickle=False) as index:
        labels = index["labels"]
        heldout = index["heldout_controls"]
        if x.dtype != np.float32 or x.shape != (len(labels), len(index["genes"])):
            raise ValueError("Invalid Norman matrix shape or dtype")
    fold = manifest["folds"][str(split)]
    train, valid, test = _masks(labels, heldout, fold)
    if cfg["protocol"] == "cellflow":
        markers = np.arange(x.shape[1])
        pca = np.load(path / f"pca_{split}.npy", allow_pickle=False)
        if pca.shape != (x.shape[1], 10) or not np.isfinite(pca).all():
            raise ValueError("Invalid CellFlow PCA directions")
    else:
        markers = np.asarray([fold["markers"][k] for k in fold["test"]], dtype=np.int64)
        pca = None
    return NormanBiolordSplit(
        x=x,
        train=grouped_rows(labels, train),
        valid=grouped_rows(labels, valid),
        test=grouped_rows(labels, test),
        eval_genes=markers,
        fingerprint=_digest({"dataset": digest, "split": split}),
        groups=fold["groups"],
        pca=pca,
        heldout_controls=heldout,
    )
