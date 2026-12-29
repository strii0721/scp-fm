"""Count panels and fixed condition-disjoint splits, independent of label fitting."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(os.environ.get("POP_RUN", ROOT.parent / "scp-fm")).resolve()
OUT = BASE / "outputs/exp_269"
CONFIG = yaml.safe_load((ROOT / "configs/experiments/exp_269.yaml").read_text())
ROLES = ("train", "val", "test")


def column(table, key):
    d = table[key]
    if isinstance(d, h5py.Group):
        ids = d["codes"][:]
        if ids.min() < 0:
            raise ValueError("Missing categories")
        return d["categories"].asstr()[:][ids].astype(str)
    return d.asstr()[:].astype(str)


def split_ids(spec, role):
    p = BASE / "data" / (spec["file"] if "file" in spec else spec[role])
    with h5py.File(p) as f:
        data = f["layers/counts"]
        obs = f["obs"]
        n, g = data.shape
        if g != spec["genes"]:
            raise ValueError("Wrong gene panel")
        genes = column(f["var"], f["var"].attrs["_index"])
        assert len(genes) == len(set(genes)) == g
        selected = (
            (column(obs, spec["split"]) == role)
            if "split" in spec
            else np.ones(n, bool)
        )
        labels = column(obs, "condition")[selected]
        barcodes = column(obs, "cell_barcode")[selected]
        ids = np.flatnonzero(selected)
        assert len(ids) == len(set(barcodes)) > 0
    return p, genes, ids, labels, barcodes


def audit(panel):
    spec = CONFIG["datasets"][panel]
    groups = {r: split_ids(spec, r) for r in ROLES}
    report = {}
    for i, r in enumerate(ROLES):
        p, genes, ids, labels, bc = groups[r]
        for q in ROLES[:i]:
            np.testing.assert_array_equal(groups[q][1], genes)
            if set(bc) & set(groups[q][4]) or set(labels) & set(groups[q][3]):
                raise ValueError(f"Cell or condition overlap: {r} {q}")
        keys, count = np.unique(labels, return_counts=True)

        def digest(a):
            return hashlib.sha256("\n".join(a).encode()).hexdigest()

        report[r] = {
            "file": p.name,
            "genes": len(genes),
            "cells": len(ids),
            "conditions": len(keys),
            "eligible": int((count >= CONFIG["cells"]).sum()),
            "barcodes": digest(bc),
            "gene_order": digest(genes),
            "labels": digest(labels),
        }
    return report


def log_cp10k(counts):
    if (
        counts.ndim != 2
        or not counts.size
        or counts.dtype.kind not in "iu"
        or counts.min() < 0
    ):
        raise ValueError("Expected a nonnegative count matrix")
    total = counts.sum(1, dtype=np.float64)
    if total.min() <= 0:
        raise ValueError("Empty cell")
    return np.log1p(counts * (10000 / total[:, None])).astype("f")


def read(panel, role):
    spec = CONFIG["datasets"][panel]
    p, genes, ids, labels, _ = split_ids(spec, role)
    result = np.empty((len(ids), len(genes)), np.float32)
    counts_sha = hashlib.sha256()
    with h5py.File(p) as f:
        counts = f["layers/counts"]
        for start in range(0, len(ids), 2048):
            take = ids[start : start + 2048]
            raw = counts[take[0] : take[-1] + 1][take - take[0]]
            if (
                not np.isfinite(raw).all()
                or raw.max() > 65535
                or raw.min() < 0
                or not np.array_equal(raw, np.rint(raw))
            ):
                raise ValueError("Invalid measured counts")
            c = raw.astype("<u2")
            counts_sha.update(c.tobytes())
            result[start : start + len(take)] = log_cp10k(c)
    return result, labels, genes, counts_sha.hexdigest()


def draw_groups(labels, panel, role, seed):
    n = CONFIG["cells"]
    stream = [seed, list(CONFIG["datasets"]).index(panel), ROLES.index(role)]
    rng = np.random.default_rng(stream)
    groups = {}
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        if len(idx) >= n:
            groups[str(label)] = rng.permutation(idx)[: 2 * n]
    return groups


def save_json(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".writing")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(p)
