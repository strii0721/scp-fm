"""Small dense-H5AD fixtures for the registered Replogle holdout."""

import json
import pickle

import h5py
import numpy as np
import pytest
import yaml

from src.data.perturbdiff import load_split, prepare
from src.preprocess.pop_fm_preprocess import checksum


def _categorical(obs, name, values):
    group = obs.create_group(name)
    cats, ids = np.unique(values, return_inverse=True)
    group.create_dataset("categories", data=cats.astype("S"))
    group.create_dataset("codes", data=ids)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "toy.h5ad"
    x = np.arange(70, dtype="f4").reshape(14, 5) / 10
    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=x)
        obs, var = f.create_group("obs"), f.create_group("var")
        obs.attrs["_index"] = "cell_barcode"
        obs.create_dataset(
            "cell_barcode", data=np.array([f"c{i}" for i in range(14)], dtype="S")
        )
        var.attrs["_index"] = "gene_name_index"
        var.create_dataset(
            "gene_name_index", data=np.array([f"g{i}" for i in range(5)], dtype="S")
        )
        var.create_dataset(
            "highly_variable", data=np.array([False, True, False, True, True])
        )
        _categorical(obs, "gene", ["non-targeting"] * 2 + list("VVTTAAVVTTBB"))
        _categorical(obs, "cell_line", ["hepg2", "k562"] + ["hepg2"] * 6 + ["k562"] * 6)
    spec = {
        "dataset_name": "replogle",
        "holdout_celltype": ["hepg2"],
        "holdout_batches": [],
        "pert_col": "gene",
        "cell_line_key": "cell_line",
        "control_pert": "non-targeting",
        "holdout_pert": {"validation": ["V", "W"], "test": ["T", "X"]},
    }
    spec_file = path.with_name("split.yaml")
    spec_file.write_text(yaml.safe_dump(spec))
    genes = path.with_name("hvg.pkl")
    genes.write_bytes(pickle.dumps(["g4", "g1", "g3"], protocol=4))
    cfg = {
        "protocol": "perturbdiff",
        "sha256": checksum(path),
        "gene_file": genes.name,
        "gene_sha256": checksum(genes),
        "split_file": spec_file.name,
        "split_sha256": checksum(spec_file),
        "n_obs": 14,
        "n_vars": 5,
        "n_genes": 3,
        "splits": [1],
        "heldout_line": "hepg2",
        "control_label": "non-targeting",
        "observed_conditions": {"train": 4, "validation": 1, "test": 1},
        "requested_targets": {"validation": 2, "test": 2},
        "perturbation_cells": {"train": 8, "validation": 2, "test": 2},
        "control_cells": {"hepg2": 1, "k562": 1},
    }
    return path, tmp_path / "cache", cfg, x


def test_preserve_official_order_and_observed_holdouts(source):
    path, root, cfg, x = source
    prepare(path, root, cfg)
    split = load_split(root, 1, cfg)
    np.testing.assert_array_equal(split.x, x[:, [4, 1, 3]])
    np.testing.assert_array_equal(split.genes, ["g4", "g1", "g3"])
    np.testing.assert_array_equal(split.eval_genes, [0, 1, 2])
    assert split.groups == {"T": "hepg2"}
    assert list(split.valid) == ["V"] and list(split.test) == ["T"]
    np.testing.assert_array_equal(split.control, [0])
    np.testing.assert_array_equal(split.valid["V"], [2, 3])
    np.testing.assert_array_equal(split.test["T"], [4, 5])
    assert {k: v.tolist() for k, v in split.train.items()} == {
        "k562::T": [10, 11],
        "k562::V": [8, 9],
        "hepg2::A": [6, 7],
        "k562::B": [12, 13],
    }
    manifest = json.loads((root / "perturbdiff" / "manifest.json").read_text())
    assert manifest["missing_targets_in_heldout_line"] == {
        "validation": ["W"],
        "test": ["X"],
    }
    prepare(path, root, cfg)
    assert split.fingerprint == load_split(root, 1, cfg).fingerprint


@pytest.mark.parametrize("key", ["sha256", "gene_sha256", "split_sha256"])
def test_check_original_files(source, key):
    path, root, cfg, _ = source
    cfg[key] = "wrong"
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare(path, root, cfg)
    assert not (root / "perturbdiff").exists()


@pytest.mark.parametrize(
    "genes",
    [["g1", "g1", "g4"], ["g0", "g1", "g4"], {"g4", "g1", "g3"}, [int, str, list]],
)
def test_reject_wrong_genes_and_nonliteral_pickle(source, genes):
    path, root, cfg, _ = source
    p = path.with_name(cfg["gene_file"])
    p.write_bytes(pickle.dumps(genes, protocol=4))
    cfg["gene_sha256"] = checksum(p)
    with pytest.raises(ValueError):
        prepare(path, root, cfg)


@pytest.mark.parametrize(
    "bad",
    ["overlap", "batch", "control", "target_count", "cell_count", "control_count"],
)
def test_reject_changed_holdouts_and_counts(source, bad):
    path, root, cfg, _ = source
    p = path.with_name(cfg["split_file"])
    spec = yaml.safe_load(p.read_text())
    if bad == "overlap":
        spec["holdout_pert"]["test"][1] = "V"
    elif bad == "batch":
        spec["holdout_batches"] = [8]
    elif bad == "control":
        spec["holdout_pert"]["validation"][1] = "non-targeting"
    elif bad == "target_count":
        cfg["requested_targets"]["test"] = 1
    elif bad == "cell_count":
        cfg["perturbation_cells"]["train"] = 10
    else:
        cfg["control_cells"]["k562"] = 2
    p.write_text(yaml.safe_dump(spec))
    cfg["split_sha256"] = checksum(p)
    with pytest.raises(ValueError):
        prepare(path, root, cfg)


def test_reject_invalid_expression(source):
    path, root, cfg, _ = source
    with h5py.File(path, "r+") as f:
        f["X"][1, 1] = np.nan
    cfg["sha256"] = checksum(path)
    with pytest.raises(ValueError, match="log-expression"):
        prepare(path, root, cfg)
    assert not (root / "perturbdiff").exists()


def test_reject_changed_cache(source):
    path, root, cfg, _ = source
    prepare(path, root, cfg)
    loaded = load_split(root, 1, cfg)
    assert not loaded.x.flags.writeable
    with pytest.raises(ValueError, match="Incompatible"):
        load_split(root, 2, cfg)
    with (root / "perturbdiff" / "x.npy").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_split(root, 1, cfg)
