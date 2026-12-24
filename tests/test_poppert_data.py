"""Synthetic checks for PopPert's two archive formats and held-out conditions."""

import hashlib
import json
import pickle
import zipfile

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data import poppert as pp


def _example(tmp_path):
    archive = tmp_path / "source"
    archive.mkdir()
    cfg = {
        "protocol": "poppert",
        "splits": [1],
        "control_seed": 42,
        "control_limit": 2,
        "vocab": "vocab.json",
    }
    names = ["A", "B", "C", "D", "E", "never"]
    (archive / "vocab.json").write_text(
        json.dumps(dict(zip(names, range(len(names)), strict=True)))
    )
    cfg["vocab_sha256"] = pp.checksum(archive / "vocab.json")
    split = archive / "example.toml"
    split.write_text('[K562]\nval=["C"]\ntest=["D"]\n')
    spec = {
        "name": "norman",
        "controlled_line": "K562",
        "file": "norman.pt",
        "split_file": "example.toml",
        "split_sha256": pp.checksum(split),
        "n_source": 12,
        "n_genes": 5,
        "n_hvg": 6,
        "gene_sha256": hashlib.sha256(b"A\nB\nC\nD\nE").hexdigest(),
        "cells": {"K562": 12},
        "conditions": {"K562": 4},
        "controls": {"K562": 3},
        "validation_cells": 3,
        "test_cells": 3,
        "split_conditions": [2, 1, 1],
    }
    cfg["datasets"] = [spec]
    return archive, cfg, spec


def _legacy(archive, spec, bad_ctrl=False):
    labels = [-1, 0, 2, 3] * 3
    counts = np.arange(12 * 5).reshape(12, 5).astype(np.float32) + 1
    counts[1, 0] = 0
    counts[6, 3] = 125
    values = np.log1p(counts)
    raw = {
        "genes": [np.flatnonzero(r) for r in values],
        "expressions": [r[r > 0] for r in values],
        "base_idx": [int(t == -1) for t in labels],
        "single_ctrl": labels,
        "cls_name": [],
    }
    if bad_ctrl:
        raw["base_idx"][0] = 0
    with zipfile.ZipFile(archive / spec["file"], "w") as z:
        z.writestr("norman/data.pkl", pickle.dumps(raw, protocol=2))
        z.writestr("norman/version", "3")
    spec["sha256"] = pp.checksum(archive / spec["file"])
    return values


def _h5ad(archive, spec):
    spec.update(
        name="replogle",
        file="replogle.h5ad",
        n_source=21,
        n_hvg=5,
        n_genes=4,
        gene_sha256=hashlib.sha256(b"E\nA\nB\nD").hexdigest(),
    )
    spec["cells"]["other"] = 8
    spec["conditions"]["other"] = 4
    spec["controls"]["other"] = 2
    values = np.log1p(np.arange(21 * 6).reshape(21, 6).astype(np.float32))
    with h5py.File(archive / spec["file"], "w") as f:
        f["X"] = values
        obs = f.create_group("obs")
        obs.attrs["_index"] = "barcode"
        obs["barcode"] = [f"cell{i}" for i in range(len(values))]
        obs["gene"] = (
            ["non-targeting", "A", "C", "D"] * 3
            + ["missing"]
            + ["non-targeting", "A", "C", "D"] * 2
        )
        obs["cell_line"] = ["K562"] * 13 + ["other"] * 8
        var = f.create_group("var")
        var.attrs["_index"] = "gene"
        var["gene"] = ["E", "missing", "A", "C", "B", "D"]
        var["highly_variable"] = [True, True, True, False, True, True]
    spec["sha256"] = pp.checksum(archive / spec["file"])
    return np.delete(values, 12, axis=0)[:, [0, 2, 4, 5]]


@pytest.mark.parametrize("reader", [_h5ad, _legacy])
def test_reader(tmp_path, reader):
    archive, cfg, spec = _example(tmp_path)
    expected = reader(archive, spec)
    root = tmp_path / "ds"
    if reader is _legacy:
        sc = pytest.importorskip("scanpy")
        ref = sc.AnnData(
            csr_matrix(np.column_stack((expected, np.zeros(12, dtype=np.float32))))
        )
        sc.pp.highly_variable_genes(ref, n_top_genes=6, subset=False)
        assert ref.var.highly_variable.tolist() == [True] * 5 + [False]
    pp.prepare(archive, root, cfg)
    pp.prepare(archive, root, cfg)
    pop = pp.load_split(root, 1, cfg)
    np.testing.assert_array_equal(pop.x, expected)
    np.testing.assert_array_equal(
        pop.control, np.random.RandomState(42).choice([0, 4, 8], 2, replace=False)
    )
    np.testing.assert_array_equal(pop.train["control"], [0, 4, 8])
    np.testing.assert_array_equal(pop.valid["C"], [2, 6, 10])
    np.testing.assert_array_equal(pop.test["D"], [3, 7, 11])
    assert pop.groups == {"D": spec["name"]}
    assert pop.eval_genes.tolist() == list(range(expected.shape[1]))
    if reader is _h5ad:
        assert pop.genes.tolist() == ["E", "A", "B", "D"]
        assert set(pop.train) == {
            "A",
            "control",
            "other::A",
            "other::control",
            "other::C",
            "other::D",
        }
        np.testing.assert_array_equal(pop.train["other::D"], [15, 19])
    cfg["control_seed"] = 24
    with pytest.raises(ValueError, match="Incompatible"):
        pp.load_split(root, 1, cfg)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("hash", "checksum"),
        ("gene", "gene list"),
        ("toml", "Missing"),
        ("overlap", "overlapping"),
        ("control", "Unexpected PopPert"),
    ],
)
def test_schema_failures(tmp_path, change, reason):
    archive, cfg, spec = _example(tmp_path)
    _h5ad(archive, spec)
    if change == "hash":
        spec["sha256"] = "different"
    elif change == "gene":
        spec["gene_sha256"] = "different"
    elif change == "control":
        spec["controls"]["other"] = 3
    else:
        path = archive / spec["split_file"]
        path.write_text(
            path.read_text().replace(
                '"C"', '"D"' if change == "overlap" else '"Missing"'
            )
        )
        spec["split_sha256"] = pp.checksum(path)
    with pytest.raises(ValueError, match=reason):
        pp.prepare(archive, tmp_path / "ds", cfg)


def test_invalid_flags_and_globals(tmp_path):
    archive, _cfg, spec = _example(tmp_path)
    _legacy(archive, spec, True)
    with pytest.raises(ValueError, match="control flags"):
        pp._legacy_matrix(archive / spec["file"], 12, 6)
    with zipfile.ZipFile(archive / spec["file"], "w") as z:
        z.writestr("norman/data.pkl", b"\x80\x02cdummy\nfunc\n.")
    with pytest.raises(ValueError, match="Unexpected global"):
        pp._legacy_matrix(archive / spec["file"], 12, 6)
