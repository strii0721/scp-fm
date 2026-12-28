"""CellFlow on Norman. Keep response matrices out of prediction and validation PCA out of fitting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from src.utils.scp_archive import reference_path

from src.data.benchmarks import norman_biolord as nb
from src.data.benchmarks.perturbseq import _digest, _strings
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.review.epsilon.shared import hash_array


@dataclass(frozen=True)
class TrainingData:
    expression: np.ndarray
    labels: np.ndarray
    genes: tuple[str, ...]
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class Query:
    controls: np.ndarray
    targets: tuple[str, ...]


def ordered_rows(groups):
    return np.concatenate([groups[name] for name in sorted(groups)]).astype("i8")


def metadata(cfg, project):
    cache = Path(cfg["runtime"]["dataset_root"])
    archive = project / cfg["runtime"]["archive"]
    with np.load(cache / "norman_biolord/index.npz", allow_pickle=False) as index:
        genes = tuple(index["genes"].tolist())
        labels = index["labels"]
    with h5py.File(archive, "r") as data:
        symbols = tuple(_strings(data["var/gene_name"]).tolist())
        if (
            len(set(symbols)) != len(genes)
            or tuple(nb._index(data["var"], len(genes))) != genes
        ):
            raise ValueError("Gene names and matrix columns do not agree")
    return cache, genes, symbols, labels


def verified_split(cfg, project, split):
    """Check cell sets, gene order, subgroup definitions and PCA against EXP_020/070."""
    cache, genes, symbols, labels = metadata(cfg, project)
    data = nb.load_split(cache, split, cfg["cellflow"])
    stamp = json.loads((cache / "norman_biolord/manifest.json").read_text())
    expected = json.loads(reference_path(cfg).read_text())[str(split)]
    fit, valid, test = map(ordered_rows, (data.train, data.valid, data.test))
    actual = {
        "fingerprint": data.fingerprint,
        "sha256": stamp["files"]["x.npy"],
        "gene_order": hashlib.sha256(json.dumps(genes).encode()).hexdigest(),
        "train_rows": hash_array(fit),
        "test_rows": hash_array(test),
        "groups": _digest(data.groups),
    }
    if actual != expected:
        raise ValueError(
            f"CellFlow split {split} differs in {[k for k in actual if actual[k] != expected[k]]}"
        )
    rows = np.concatenate([fit, valid, test, data.heldout_controls])
    if not np.array_equal(np.sort(rows), np.arange(len(labels))):
        raise ValueError("Split is incomplete or has shared rows")
    if not np.all(labels[data.heldout_controls] == "control"):
        raise ValueError("Inference contains non-control observations")
    return data, fit, genes, symbols, labels


def prepare(cfg, project):
    archive = project / cfg["runtime"]["archive"]
    if checksum(archive) != cfg["cellflow"]["sha256"]:
        raise ValueError("Unexpected H5AD checksum")
    nb.prepare(archive, Path(cfg["runtime"]["dataset_root"]), cfg["cellflow"])
    summary = {}
    for split in cfg["cellflow"]["splits"]:
        data, fit, genes, symbols, _ = verified_split(cfg, project, split)
        all_names = set(data.train) | set(data.valid) | set(data.test)
        targets = {g for name in all_names for g in nb._targets(name)}
        if not targets.issubset(symbols):
            raise ValueError("Missing Norman gene identities")
        if not (
            len(data.heldout_controls)
            == cfg.get("encoding", {}).get("capacity", cfg["cellflow"]["heldout_controls"])
            == cfg.get("evaluation", {}).get("cells", cfg["cellflow"]["heldout_controls"])
        ):
            raise ValueError("Unexpected CellFlow control or output count")
        summary[split] = {
            "fit_cells": len(fit),
            "training_controls": len(data.train["control"]),
            "inference_controls": len(data.heldout_controls),
            "heldout_rows_sha256": hash_array(data.heldout_controls),
            "train_conditions": len(data.train) - 1,
            "validation_conditions": len(data.valid),
            "test_conditions": len(data.test),
            "test_cells": sum(map(len, data.test.values())),
            "group_sizes": {
                g: list(data.groups.values()).count(g) for g in ("S", "D0", "D1", "D2")
            },
            "genes": len(genes),
            "target_genes": len(targets),
            "fingerprint": data.fingerprint,
        }
        print(split, summary[split], flush=True)
    return summary


def train_validation(cfg, project, split):
    data, fit, genes, symbols, labels = verified_split(cfg, project, split)
    train = TrainingData(data.x[fit], labels[fit], genes, symbols)
    query = Query(data.x[data.heldout_controls], tuple(sorted(data.valid)))
    truth = np.stack(
        [data.x[data.valid[k]].mean(0, dtype=np.float64) for k in query.targets]
    )
    return train, query, truth


def test_query(cfg, project, split):
    data, _, genes, symbols, _ = verified_split(cfg, project, split)
    return (
        Query(data.x[data.heldout_controls], tuple(sorted(data.test))),
        genes,
        symbols,
    )


def target_ids(labels, symbols, device):
    """Two unordered targets, or a target plus a masked entry. No learned test IDs."""
    lookup = {g: i for i, g in enumerate(symbols)}
    pairs = []
    for label in labels:
        targets = sorted(nb._targets(label))
        if len(targets) not in (1, 2):
            raise ValueError(f"Not a perturbation: {label}")
        pairs.append([lookup[g] for g in targets] + [-1] * (2 - len(targets)))
    return torch.tensor(pairs, dtype=torch.long, device=device)


def gene_features(controls, n_hvg):
    """Control-only Pearson correlations; explicitly flag genes of zero variance."""
    if controls.ndim != 2 or not 0 < n_hvg <= controls.shape[1]:
        raise ValueError("Bad control matrix")
    x = controls.double()
    x = x - x.mean(0)
    norms = x.norm(dim=0)
    ids = torch.argsort(norms, descending=True, stable=True)[:n_hvg]
    if not norms[ids[-1]] > 0:
        raise ValueError("Not enough varying genes in training controls")
    x = x / torch.where(norms > 0, norms, 1.0)
    return torch.cat((x.T @ x[:, ids], (norms == 0)[:, None]), 1).float(), ids
