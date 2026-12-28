"""Fitting and standalone checkpoints for the measured-population encoder.

Keep projection and dictionary parameters only. Neither the fitted bundle nor
its model identifier requires access to any individual training or test cell.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.nn.pop_fm.epsilon.block_population import (
    BlockPopulation,
    BlockTree,
    fit_dictionary,
)
from src.nn.pop_fm.shared.projection import training_components

PROJECTION = ("genes", "location", "loadings", "variance")
DICTIONARY = ("centers", "axis", "threshold")
FORMAT = "epsilon-pairs-1"


def fingerprint(values, names):
    digest = hashlib.sha256()
    for name in names:
        v = np.ascontiguousarray(values[name])
        if v.dtype.hasobject:
            raise ValueError("Object data are not supported")
        digest.update(repr((name, v.dtype.str, v.shape)).encode())
        digest.update(v.tobytes())
    return digest.hexdigest()


def _validate_genes(genes):
    a = np.asarray(list(genes))
    if (
        a.ndim != 1
        or a.dtype.kind != "U"
        or not a.size
        or (a == "").any()
        or len(np.unique(a)) != len(a)
    ):
        raise ValueError("Expected distinct, nonempty gene names")
    return a


class _GroupedRows:
    """Materialize only the requested training rows from a dense array or memmap."""

    def __init__(self, expression, order):
        self.expression = expression
        self.order = order
        self.shape = expression.shape

    def __len__(self):
        return len(self.order)

    def __getitem__(self, section):
        return self.expression[self.order[section]]


def fit_parameters(expression, conditions, genes, config, device):
    """Fit covariance on all supplied training cells and sample one profile per group."""
    x = np.asarray(expression)
    labels = np.asarray(conditions)
    genes = _validate_genes(genes)
    width = config["capacity"]
    depth = config["depth"]
    block = config["fit_block"]
    if x.ndim != 2 or not len(x) or x.shape[1] != len(genes) or x.dtype != np.float32:
        raise ValueError("Expected a nonempty float32 training matrix in gene order")
    if (
        labels.shape != (len(x),)
        or labels.dtype.kind not in "Uiu"
        or (labels.dtype.kind == "U" and (labels == "").any())
    ):
        raise ValueError("Training requires one condition label per cell")
    if (
        not all(type(v) is int for v in (width, depth, block))
        or min(width, block) < 1
        or not 2 <= depth <= 16
    ):
        raise ValueError("Invalid capacity, block size or depth")
    for i in range(0, len(x), block):
        part = x[i : i + block]
        if not np.isfinite(part).all() or (part < 0).any():
            raise ValueError("Expected finite nonnegative normalized values")
    order = np.argsort(labels, kind="stable")
    _, starts = np.unique(labels[order], return_index=True)
    pools = np.split(order, starts[1:])
    if width > min(x.shape[1], len(x) - len(pools)):
        raise ValueError(
            "Too few independent within-condition observations or genes for this capacity"
        )
    pc, _ = training_components(
        _GroupedRows(x, order), pools, (width + 1) * (width + 2) // 2, device, block
    )
    eig = pc["variance"]
    if len(eig) != width or eig[-1] <= np.finfo(np.float64).eps * max(x.shape) * eig[0]:
        raise ValueError(
            "Insufficient within-condition variance for the requested capacity"
        )
    gen = np.random.default_rng(config["seed"])
    selected = np.asarray([gen.choice(ids) for ids in pools])
    pair = np.pad(x[selected], ((0, 0), (0, len(genes) % 2))).reshape(-1, 2)
    params = {
        "genes": genes,
        **{k: pc[k] for k in PROJECTION[1:]},
        **fit_dictionary(pair, depth),
    }
    return params, (fingerprint(params, PROJECTION), fingerprint(params, DICTIONARY))


def build(params, device):
    genes = _validate_genes(params["genes"])
    w = len(params["variance"])
    if (
        params["location"].shape != (len(genes),)
        or params["loadings"].shape != (len(genes), w)
        or params["variance"].shape != (w,)
        or not 0 < w <= len(genes)
        or not all(np.isfinite(params[k]).all() for k in PROJECTION[1:])
    ):
        raise ValueError("Invalid projection parameters")
    tree = BlockTree.load(params, device)
    if tree.width != 2 or len(tree.centers) > 2**16:
        raise ValueError("Expected a two-gene dictionary")
    return BlockPopulation(params, w, tree, device)


def write_bundle(model, path):
    net = model._net

    def host(t):
        return t.detach().cpu().contiguous().numpy()

    values = {
        "genes": np.asarray(model.genes),
        "location": host(net.loc),
        "loadings": host(net.v),
        "variance": host(net.scale.square().to(torch.float32)),
        "centers": host(net.tree.centers),
        "axis": host(net.tree.axis),
        "threshold": host(net.tree.threshold),
        "model_id": np.asarray(model._id),
        "schema": np.asarray(FORMAT),
    }
    values["signature"] = np.asarray(fingerprint(values, sorted(values)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A reader cannot see a partial checkpoint. Existing files remain untouched.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
        tmp = Path(fh.name)
        try:
            np.savez_compressed(fh, **values)
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def read_bundle(path):
    with np.load(path, allow_pickle=False) as f:
        required = set(PROJECTION + DICTIONARY + ("schema", "signature", "model_id"))
        if set(f.files) != required or f["schema"].item() != FORMAT:
            raise ValueError("Unexpected model file")
        values = {k: f[k] for k in required - {"signature"}}
        if f["signature"].item() != fingerprint(values, sorted(values)):
            raise ValueError("Changed model file")
    if values["model_id"].shape != (2,) or values["model_id"].dtype.kind != "U":
        raise ValueError("Invalid model identity")
    return values, tuple(values["model_id"].tolist())
