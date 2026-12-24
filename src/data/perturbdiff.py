"""Read PerturbDiff's Replogle–Nadig cells, ordered HVGs and HepG2 holdouts."""

from __future__ import annotations

import io
import json
import pickle
import pickletools
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import yaml

from src.data.perturbseq import _digest, _index, _strings, _verify
from src.data.pop_partitions import grouped_rows
from src.preprocess.pop_fm_preprocess import checksum

_VERSION = "perturbdiff-replogle-1"
_FILES = ("x.npy", "index.npz")
_TRAIN, _VALID, _TEST, _CONTROL = range(4)


@dataclass(frozen=True)
class PerturbDiffSplit:
    x: np.ndarray
    train: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    eval_genes: np.ndarray
    fingerprint: str
    groups: dict[str, str]
    genes: np.ndarray
    control: np.ndarray


class _StringListUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("The HVG list must not contain global objects")


def _names(value, expected):
    if (
        type(value) is not list
        or len(value) != expected
        or any(type(v) is not str or not v for v in value)
        or len(set(value)) != expected
    ):
        raise ValueError("Expected a unique nonempty name for each entry")
    return value


def _genes(path, count):
    # The official file is a flat list of Unicode strings. Reject class
    # instantiation and all opcodes unrelated to this representation.
    raw = path.read_bytes()
    allowed = {
        "PROTO",
        "FRAME",
        "EMPTY_LIST",
        "MARK",
        "APPENDS",
        "APPEND",
        "MEMOIZE",
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "STOP",
    }
    if any(op.name not in allowed for op, _, _ in pickletools.genops(raw)):
        raise ValueError("Unsupported object in the PerturbDiff gene file")
    return _names(_StringListUnpickler(io.BytesIO(raw)).load(), count)


def _metadata(data, spec, selected, cfg):
    line, control = cfg["heldout_line"], cfg["control_label"]
    if (
        cfg["protocol"] != "perturbdiff"
        or cfg["splits"] != [1]
        or spec["dataset_name"] != "replogle"
        or spec["holdout_celltype"] != [line]
        or spec["holdout_batches"]
        or spec["control_pert"] != control
        or spec["cell_line_key"] != "cell_line"
        or spec["pert_col"] != "gene"
    ):
        raise ValueError("Unexpected PerturbDiff holdout definition")
    candidates = {
        k: set(_names(spec["holdout_pert"][k], cfg["requested_targets"][k]))
        for k in ("validation", "test")
    }
    if candidates["validation"] & candidates["test"] or any(
        control in s for s in candidates.values()
    ):
        raise ValueError("Overlapping holdouts or held-out control")
    genes = _index(data["var"], cfg["n_vars"])
    hvg = data["var/highly_variable"][:]
    if (
        hvg.dtype != np.bool_
        or hvg.shape != genes.shape
        or set(genes[hvg]) != set(selected)
        or len(selected) != cfg["n_genes"]
    ):
        raise ValueError("Selected genes differ from the PerturbDiff HVGs")
    columns = {name: i for i, name in enumerate(genes)}
    order = np.array([columns[name] for name in selected], dtype=np.int64)

    obs = data["obs"]
    cells = _index(obs, cfg["n_obs"])
    lines, targets = (_strings(obs[k]).astype(str) for k in ("cell_line", "gene"))
    if (
        lines.shape != cells.shape
        or targets.shape != cells.shape
        or set(lines) != set(cfg["control_cells"])
        or "" in targets
        or any("::" in k for k in set(lines) | set(targets))
    ):
        raise ValueError("Invalid Replogle cell annotations")
    is_ctrl = targets == control
    controls = {k: int(np.sum(is_ctrl & (lines == k))) for k in cfg["control_cells"]}
    if controls != cfg["control_cells"]:
        raise ValueError("PerturbDiff control counts differ from registration")

    # A gene held out in HepG2 may still be seen in other cell lines. Only
    # perturbations enter model fitting; controls are reserved for scoring.
    in_line = lines == line
    role = np.full(len(cells), _TRAIN, dtype=np.uint8)
    role[is_ctrl] = _CONTROL
    for key, code in (("validation", _VALID), ("test", _TEST)):
        role[in_line & np.isin(targets, sorted(candidates[key]))] = code
    labels = np.char.add(np.char.add(lines, "::"), targets)
    labels[role != _TRAIN] = targets[role != _TRAIN]
    missing = {}
    for name, code in (("train", _TRAIN), ("validation", _VALID), ("test", _TEST)):
        names, counts = np.unique(labels[role == code], return_counts=True)
        if (
            len(names) != cfg["observed_conditions"][name]
            or counts.sum() != cfg["perturbation_cells"][name]
            or not len(names)
        ):
            raise ValueError(f"PerturbDiff {name} counts differ from registration")
        if code != _TEST and counts.min() < 2:
            raise ValueError(f"Too few cells for MMD in {name}")
        if code != _TRAIN:
            missing[name] = sorted(candidates[name].difference(names))
    index = {
        "cells": cells,
        "genes": np.asarray(selected),
        "columns": order,
        "labels": labels,
        "roles": role,
        "control": np.flatnonzero(in_line & is_ctrl),
    }
    return index, missing


def _write_hvg_matrix(path, x, columns, cfg):
    """Read contiguous blocks of dense X, selecting columns in the published order."""
    if (
        not isinstance(x, h5py.Dataset)
        or x.dtype != np.float32
        or x.shape != (cfg["n_obs"], cfg["n_vars"])
    ):
        raise ValueError("Unexpected PerturbDiff expression matrix")
    dest = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(x), len(columns))
    )
    for start in range(0, len(x), 2048):
        stop = min(start + 2048, len(x))
        block = x[start:stop, :][:, columns]
        if not np.isfinite(block).all() or block.min() < 0:
            raise ValueError("Expected finite nonnegative log-expression")
        dest[start:stop] = block
    dest.flush()


def prepare(archive: Path, root: Path, cfg: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "perturbdiff"
    if dest.exists():
        load_split(root, cfg["splits"][0], cfg)
        return
    spec_file = archive.with_name(cfg["split_file"])
    gene_file = archive.with_name(cfg["gene_file"])
    for path, key in (
        (spec_file, "split_sha256"),
        (gene_file, "gene_sha256"),
        (archive, "sha256"),
    ):
        if checksum(path) != cfg[key]:
            raise ValueError(f"PerturbDiff source checksum mismatch: {path}")
    spec = yaml.safe_load(spec_file.read_text(encoding="utf-8"))
    selected = _genes(gene_file, cfg["n_genes"])
    with tempfile.TemporaryDirectory(prefix=".perturbdiff-", dir=root) as tmp:
        path = Path(tmp)
        with h5py.File(archive, "r") as data:
            index, missing = _metadata(data, spec, selected, cfg)
            _write_hvg_matrix(path / "x.npy", data["X"], index["columns"], cfg)
        np.savez(path / "index.npz", **index)
        manifest = {
            "version": _VERSION,
            "config": cfg,
            "missing_targets_in_heldout_line": missing,
            "files": {name: checksum(path / name) for name in _FILES},
        }
        manifest["sha256"] = _digest(manifest)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
        path.rename(dest)


def load_split(root: Path, split: int, cfg: dict) -> PerturbDiffSplit:
    path = root / "perturbdiff"
    manifest = json.loads((path / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    if (
        digest != _digest(manifest)
        or manifest["version"] != _VERSION
        or manifest["config"] != cfg
        or split != 1
        or cfg["splits"] != [1]
    ):
        raise ValueError("Incompatible PerturbDiff cache, configuration or split")
    for name in _FILES:
        f = path / name
        stat = f.stat()
        _verify(f, stat.st_size, stat.st_ctime_ns, manifest["files"][name])
    x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "index.npz", allow_pickle=False) as index:
        labels, role = index["labels"], index["roles"]
        genes, control = index["genes"], index["control"]
    if (
        x.shape != (cfg["n_obs"], cfg["n_genes"])
        or x.dtype != np.float32
        or len(genes) != x.shape[1]
        or labels.shape != role.shape
        or role.shape != (x.shape[0],)
        or len(control) != cfg["control_cells"][cfg["heldout_line"]]
        or not np.all(role[control] == _CONTROL)
    ):
        raise ValueError("Invalid PerturbDiff cache")
    test = grouped_rows(labels, role == _TEST)
    return PerturbDiffSplit(
        x=x,
        train=grouped_rows(labels, role == _TRAIN),
        valid=grouped_rows(labels, role == _VALID),
        test=test,
        eval_genes=np.arange(len(genes)),
        genes=genes,
        control=control,
        groups={k: cfg["heldout_line"] for k in test},
        fingerprint=_digest({"dataset": digest, "split": split}),
    )
