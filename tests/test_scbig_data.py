"""Regression tests for scBIG's three-file, target-disjoint input sets."""

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data import scbig


def _strcol(g, key, values):
    g.create_dataset(key, data=np.asarray(values, dtype=h5py.string_dtype()))


def _example(tmp_path, name="holdout", flaw=None):
    spec = {"name": name, "n_genes": 3, "control_cells": 2}
    cfg = {"protocol": "scbig", "splits": [1], "datasets": [spec]}
    rows = {"train": ["control", "control", "E", "E"], "val": ["A", "A"]}
    if name == "holdout":
        rows["test"] = ["B", "B", "C_D", "C_D"]
        spec["test_groups"] = {"single": 1, "double": 1}
    elif name == "rpe1":
        rows["test"] = ["B_ctrl", "B_ctrl"]
        spec["test_groups"] = {"rpe1": 1}
    else:
        rows["test"] = ["C_D", "C_D"]
        spec["test_groups"] = {"additive": 1}
    expected = []
    for i, (role, labels) in enumerate(rows.items()):
        p = tmp_path / f"{role}.h5ad"
        cells = [f"{role}-{j}" for j in range(len(labels))]
        genes = ["B", "A", "E"]
        if role == "val":
            if flaw == "cell":
                cells[0] = "train-0"
            if flaw == "gene":
                genes.reverse()
            if flaw == "label":
                labels[:] = ["E", "E"]
        x = np.log1p(np.arange(len(labels) * 3, dtype="f").reshape(-1, 3) + i)
        if role == "test" and flaw == "nan":
            x[0, 0] = np.nan
        expected.append(x)
        with h5py.File(p, "w") as f:
            obs, var = f.create_group("obs"), f.create_group("var")
            obs.attrs["_index"] = "barcode"
            var.attrs["_index"] = "gene_name"
            _strcol(obs, "barcode", cells)
            _strcol(var, "gene_name", genes)
            _strcol(obs, "condition", labels)
            genes_by_label = [
                [] if k == "control" else [v for v in k.split("_") if v != "ctrl"]
                for k in labels
            ]
            _strcol(obs, "pert1", [(v + ["ctrl"])[0] for v in genes_by_label])
            _strcol(obs, "pert2", [(v + ["ctrl", "ctrl"])[1] for v in genes_by_label])
            obs["nperts"] = [len(v) for v in genes_by_label]
            obs["is_control"] = [not v for v in genes_by_label]
            if role == "train" and flaw == "control":
                obs["is_control"][0] = False
            if role == "test" and flaw == "pert":
                obs["nperts"][0] = 2
            if role == "val":
                csr = csr_matrix(x)
                group = f.create_group("X")
                group.attrs["encoding-type"] = "csr_matrix"
                group.attrs["shape"] = x.shape
                for k in ("data", "indices", "indptr"):
                    group[k] = getattr(csr, k)
                if flaw == "csr":
                    group["indptr"][0] = 1
            else:
                f["X"] = x
            f.create_group("layers")["counts"] = np.zeros_like(x)
        spec[role] = {
            "file": p.name,
            "cells": len(labels),
            "conditions": len(set(labels)),
            "sha256": scbig.checksum(p),
        }
    return cfg, np.concatenate(expected)


@pytest.mark.parametrize("name", ["holdout", "rpe1", "additive"])
def test_original_scale_genes_and_control_rows(tmp_path, name):
    cfg, expected = _example(tmp_path, name)
    dest = tmp_path / "cache"
    scbig.prepare(tmp_path, dest, cfg)
    scbig.prepare(tmp_path, dest, cfg)
    data = scbig.load_split(dest, 1, cfg)
    np.testing.assert_array_equal(data.x, expected)
    assert not data.x.flags.writeable
    assert list(data.genes) == ["B", "A", "E"]
    np.testing.assert_array_equal(data.eval_genes, np.arange(3))
    np.testing.assert_array_equal(data.control, [0, 1])
    np.testing.assert_array_equal(data.train["E"], [2, 3])
    np.testing.assert_array_equal(data.valid["A"], [4, 5])
    assert set(data.test) == set(data.groups)
    if name == "holdout":
        assert data.groups == {"B": "single", "C_D": "double"}
        np.testing.assert_array_equal(data.test["B"], [6, 7])
        np.testing.assert_array_equal(data.test["C_D"], [8, 9])
    else:
        assert set(data.groups.values()) == {name}


@pytest.mark.parametrize(
    ("flaw", "match"),
    [
        ("cell", "Overlapping"),
        ("gene", "gene order"),
        ("label", "Overlapping"),
        ("control", "controls"),
        ("pert", "annotations"),
        ("nan", "log-expression"),
        ("csr", "CSR offsets"),
    ],
)
def test_invalid_partitions(tmp_path, flaw, match):
    cfg, _ = _example(tmp_path, flaw=flaw)
    dest = tmp_path / "cache"
    with pytest.raises(ValueError, match=match):
        scbig.prepare(tmp_path, dest, cfg)
    assert not (dest / "scbig").exists()


def test_source_and_cache_identity(tmp_path):
    cfg, _ = _example(tmp_path)
    dest = tmp_path / "cache"
    scbig.prepare(tmp_path, dest, cfg)
    cfg["datasets"][0]["n_genes"] = 2
    with pytest.raises(ValueError, match="configuration"):
        scbig.load_split(dest, 1, cfg)
    cfg["datasets"][0]["n_genes"] = 3
    with (dest / "scbig/split_1/x.npy").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        scbig.load_split(dest, 1, cfg)
    cfg["datasets"][0]["train"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        scbig.prepare(tmp_path, tmp_path / "new", cfg)
