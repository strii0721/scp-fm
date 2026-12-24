"""Read PerturbNet's Norman count matrix and five published holdout splits."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from src.data.perturbseq import _digest, _index, _strings, _verify, _write_matrix
from src.data.pop_partitions import grouped_rows
from src.preprocess.pop_fm_preprocess import checksum

_VERSION = "perturbnet-norman-1"
_COLUMNS = {
    i: f"{i}{suffix}_ge_selected_holdout"
    for i, suffix in enumerate(("st", "nd", "rd", "th", "th"), start=1)
}


@dataclass(frozen=True)
class PerturbNetSplit:
    x: np.ndarray
    train: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    eval_genes: np.ndarray
    fingerprint: str
    groups: dict[str, str]
    table4: frozenset[str]
    full_test: dict[str, np.ndarray] | None = None


def _markers(data, genes, conditions, cfg):
    n = cfg["n_de"]
    names = data["uns"][cfg["de_key"]]["names"]
    if n < 1 or names.ndim != 1 or len(names) < n or not names.dtype.names:
        raise ValueError("Expected a ranked gene table indexed by perturbation")
    ranks = names[:n]
    columns = {g: i for i, g in enumerate(genes)}
    by_condition = {}
    for k in sorted(conditions):
        if k not in ranks.dtype.names:
            raise ValueError(f"Missing DE genes for {k}")
        values = [v.decode() if isinstance(v, bytes) else str(v) for v in ranks[k]]
        if len(set(values)) != n or not set(values).issubset(columns):
            raise ValueError(f"Invalid DE genes for {k}")
        by_condition[k] = [columns[v] for v in values]
    return by_condition


def _reference_rows(test, n_train, cfg):
    """Reproduce the ordered test draws from Benchmark_Norman_Example.ipynb."""
    rng = np.random.RandomState(cfg["reference_seed"])
    limit = cfg["max_reference_cells"]
    if limit < 1:
        raise ValueError("Expected a positive reference sample size")
    refs = {}
    for k in sorted(test):
        ids = test[k]
        if len(ids) > limit:
            ids = rng.choice(ids, limit, replace=False)
        refs[k] = ids
        # The authors draw training library sizes between test conditions.
        # Consume the same indices to preserve the subsequent reference draws.
        rng.choice(n_train, len(ids), replace=True)
    return refs


def _fold(obs, keep, labels, arity, cfg, idx):
    split = cfg["splits"][idx]
    roles = _strings(obs[_COLUMNS[split]])
    train_mask = keep & (roles == "train")
    test_mask = keep & (roles == "test")
    train, test = set(labels[train_mask]), set(labels[test_mask])
    if train & test or not np.array_equal(train_mask | test_mask, keep):
        raise ValueError(f"Invalid PerturbNet condition split {split}")
    if len(test) != cfg["test_conditions"][idx]:
        raise ValueError(f"Unexpected test count for PerturbNet split {split}")
    # The published table omits double perturbations with exactly one gene
    # seen in any training perturbation, before our internal validation split.
    known = {g for k in train for g in k.split("/") if g != "ctrl"}
    table4 = sorted(
        k for k in test if arity[k] == 1 or sum(g in known for g in k.split("/")) != 1
    )
    if len(table4) != cfg["table4_conditions"][idx]:
        raise ValueError(f"Unexpected Table 4 count for split {split}")
    valid = set()
    for size in (1, 2):
        names = sorted(k for k in train if arity[k] == size)
        n = math.ceil(len(names) * cfg["validation_fraction"])
        if not 0 < n < len(names):
            raise ValueError("Invalid stratified validation size")
        rng = np.random.default_rng([cfg["split_seed"], split, size])
        rng.shuffle(names)
        valid.update(names[:n])
    # Preserve the authors' training pool size before internal validation.
    pools = grouped_rows(labels, test_mask)
    reference = _reference_rows(pools, int(train_mask.sum()), cfg)
    return {
        "train": sorted(train - valid),
        "valid": sorted(valid),
        "test": sorted(test),
        "table4": table4,
        "groups": {k: "S" if arity[k] == 1 else "D" for k in sorted(test)},
        "capped": {
            k: ids.tolist() for k, ids in reference.items() if len(ids) < len(pools[k])
        },
    }


def _metadata(data, cfg):
    splits = cfg["splits"]
    if (
        cfg["protocol"] != "perturbnet"
        or not splits
        or len(set(splits)) != len(splits)
        or not set(splits).issubset(_COLUMNS)
        or len(cfg["test_conditions"]) != len(splits)
        or len(cfg["table4_conditions"]) != len(splits)
    ):
        raise ValueError("Expected PerturbNet holdout IDs and matching test counts")
    obs = data["obs"]
    cells = _index(obs, cfg["n_obs"])
    genes = _index(data["var"], cfg["n_vars"])
    labels = _strings(obs["perturb_string"]).astype(str)
    flags = _strings(obs["if_remove"])
    keep = flags == "keep"
    if (
        set(flags) != {"keep", "remove"}
        or keep.sum() != cfg["n_kept"]
        or set(labels[keep]) & set(labels[~keep])
    ):
        raise ValueError("Invalid PerturbNet removal flags")
    # All control cells in the release are flagged for removal.
    pairs = set(zip(labels[keep], obs["num_gene_perturbed"][:][keep], strict=True))
    arity = dict(pairs)
    if len(arity) != len(pairs) or set(arity.values()) != {1, 2} or "ctrl" in arity:
        raise ValueError("Invalid single/double perturbation labels")
    for label, n in pairs:
        parts = label.split("/")
        if (
            len(parts) != 2
            or len(set(parts)) != 2
            or not all(parts)
            or parts.count("ctrl") != 2 - n
        ):
            raise ValueError(f"Inconsistent perturbation label: {label}")
    folds = {
        str(s): _fold(obs, keep, labels, arity, cfg, i) for i, s in enumerate(splits)
    }
    conditions = {k for fold in folds.values() for k in fold["test"]}
    markers = _markers(data, genes, conditions, cfg)
    index = {"cells": cells, "genes": genes, "labels": labels, "keep": keep}
    return index, folds, markers


def _prepare_counts(path, layer, keep, cfg):
    target = cfg["target_sum"]
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Expected a positive normalization target")
    # Retain original H5AD row offsets, but never expose counts from removed cells.
    _write_matrix(path, layer, (cfg["n_obs"], cfg["n_vars"]))
    matrix = np.load(path, mmap_mode="r+", allow_pickle=False)
    for i in range(0, len(matrix), 1024):
        block, mask = matrix[i : i + 1024], keep[i : i + 1024]
        block[~mask] = 0
        totals = block.sum(axis=1, dtype=np.float64)
        if np.any(block < 0) or np.any(totals[mask] <= 0):
            raise ValueError("Invalid retained count profile")
        totals[~mask] = 1
        block *= (target / totals)[:, None]
        np.log1p(block, out=block)
        if not np.isfinite(block).all():
            raise ValueError("Invalid normalized PerturbNet expression")
    matrix.flush()


def prepare(archive: Path, root: Path, cfg: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "perturbnet"
    if dest.exists():
        load_split(root, cfg["splits"][0], cfg)
        return
    if checksum(archive) != cfg["sha256"]:
        raise ValueError("PerturbNet H5AD checksum mismatch")
    with tempfile.TemporaryDirectory(prefix=".perturbnet-", dir=root) as tmp:
        path = Path(tmp)
        with h5py.File(archive, "r") as data:
            index, folds, markers = _metadata(data, cfg)
            _prepare_counts(path / "x.npy", data["layers/counts"], index["keep"], cfg)
        np.savez(path / "index.npz", **index)
        manifest = {
            "version": _VERSION,
            "config": cfg,
            "folds": folds,
            "markers": markers,
            "files": {name: checksum(path / name) for name in ("x.npy", "index.npz")},
        }
        manifest["sha256"] = _digest(manifest)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
        path.rename(dest)


def load_split(root: Path, split: int, cfg: dict) -> PerturbNetSplit:
    path = root / "perturbnet"
    manifest = json.loads((path / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    if (
        digest != _digest(manifest)
        or manifest["version"] != _VERSION
        or manifest["config"] != cfg
        or split not in cfg["splits"]
    ):
        raise ValueError("Incompatible PerturbNet cache, configuration or split")
    for name, expected in manifest["files"].items():
        f = path / name
        stat = f.stat()
        _verify(f, stat.st_size, stat.st_ctime_ns, expected)
    x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "index.npz", allow_pickle=False) as index:
        labels, keep = index["labels"], index["keep"]
        if x.dtype != np.float32 or x.shape != (len(labels), len(index["genes"])):
            raise ValueError("Invalid PerturbNet matrix shape or dtype")
    fold = manifest["folds"][str(split)]

    def pools(role):
        return grouped_rows(labels, keep & np.isin(labels, fold[role]))

    test = pools("test")
    full_test = dict(test)
    for k, ids in fold["capped"].items():
        if (
            len(set(ids)) != len(ids)
            or len(ids) != cfg["max_reference_cells"]
            or not np.isin(ids, test[k]).all()
        ):
            raise ValueError(f"Invalid PerturbNet reference set for {k}")
        test[k] = np.asarray(ids, dtype=np.int64)
    return PerturbNetSplit(
        x=x,
        train=pools("train"),
        valid=pools("valid"),
        test=test,
        full_test=full_test,
        eval_genes=np.asarray(
            [manifest["markers"][k] for k in sorted(test)], dtype=np.int64
        ),
        fingerprint=_digest({"dataset": digest, "split": split}),
        groups=fold["groups"],
        table4=frozenset(fold["table4"]),
    )
