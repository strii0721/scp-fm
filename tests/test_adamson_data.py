"""Synthetic H5AD checks for the released biolord/Adamson format."""

import json

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data.adamson import load_split, prepare
from src.preprocess.pop_fm_preprocess import checksum


def _categorical(group, key, items):
    node = group.create_group(key)
    categories, codes = np.unique(items, return_inverse=True)
    node["categories"] = categories.astype("S")
    node["codes"] = codes


@pytest.fixture
def example(tmp_path):
    source = tmp_path / "input.h5ad"
    expr = np.arange(30, dtype=np.float32).reshape(10, 3) / 13
    expr[::2, 1] = 0
    with h5py.File(source, "w") as f:
        x = f.create_group("X")
        x.attrs["encoding-type"] = "csr_matrix"
        x.attrs["shape"] = expr.shape
        csr = csr_matrix(expr)
        for key in ("indptr", "indices", "data"):
            x[key] = getattr(csr, key)
        var = f.create_group("var")
        var.attrs["_index"] = "_index"
        var["_index"] = [b"g2", b"g1", b"g3"]
        var["gene_name"] = [b"A", b"B", b"C"]
        obs = f.create_group("obs")
        obs.attrs["_index"] = "cell_barcode"
        obs["cell_barcode"] = [str(i).encode() for i in range(10)]
        labels = ["ctrl", "B+ctrl", "A+ctrl", "C+ctrl", "D+ctrl"] * 2
        obs["control"] = [int(k == "ctrl") for k in labels]
        _categorical(obs, "condition", labels)
        _categorical(obs, "condition_name", ["context_" + k for k in labels])
        for split, roles in [
            (1, ["train", "ood", "ood", "test", "train"]),
            (2, ["train", "train", "test", "ood", "ood"]),
        ]:
            _categorical(obs, f"split{split}", roles * 2)
            _categorical(
                obs,
                f"subgroup{split}",
                ["unseen_single" if k == "ood" else "Train/Val" for k in roles] * 2,
            )
        de = f.create_group("uns/top_non_zero_de_20")
        for label in labels[1:5]:
            de["context_" + label] = (
                [b"g3", b"g2"] if label == "A+ctrl" else [b"g1", b"g3"]
            )
    cfg = {
        "splits": [1, 2],
        "sha256": checksum(source),
        "n_obs": 10,
        "n_vars": 3,
        "test_conditions": 2,
        "de_key": "top_non_zero_de_20",
        "n_de": 2,
    }
    return source, tmp_path / "cache", cfg, expr


def test_original_values_official_roles_and_de_order(example):
    source, root, cfg, expr = example
    prepare(source, root, cfg)
    first, second = [load_split(root, i, cfg) for i in (1, 2)]
    assert isinstance(first.x, np.memmap) and not first.x.flags.writeable
    np.testing.assert_array_equal(first.x, expr)
    assert set(first.train) == {"control", "D+ctrl"}
    np.testing.assert_array_equal(first.train["control"], [0, 5])
    assert list(first.valid) == ["C+ctrl"]
    assert list(first.test) == ["A+ctrl", "B+ctrl"]
    np.testing.assert_array_equal(first.test["A+ctrl"], [2, 7])
    np.testing.assert_array_equal(first.eval_genes, [[2, 0], [1, 2]])
    assert list(second.test) == ["C+ctrl", "D+ctrl"]
    assert first.fingerprint != second.fingerprint
    prepare(source, root, cfg)
    assert load_split(root, 1, cfg).fingerprint == first.fingerprint
    with pytest.raises(ValueError, match="Incompatible"):
        load_split(root, 0, cfg)


@pytest.mark.parametrize(
    "defect",
    ["unknown", "duplicate", "overlap", "subgroup", "missing", "nonfinite", "barcode"],
)
def test_reject_broken_h5ad_before_publishing(example, defect):
    source, root, cfg, _ = example
    with h5py.File(source, "r+") as f:
        if defect in {"unknown", "duplicate"}:
            f["uns/top_non_zero_de_20/context_A+ctrl"][0] = (
                b"g0" if defect == "unknown" else b"g2"
            )
        elif defect == "overlap":
            f["obs/split1/codes"][3] = f["obs/split1/codes"][0]
        elif defect == "subgroup":
            f["obs/subgroup1/codes"][1] = f["obs/subgroup1/codes"][0]
        elif defect == "missing":
            f["obs/split2/codes"][0] = -1
        elif defect == "nonfinite":
            f["X/data"][0] = np.nan
        else:
            f["obs/cell_barcode"][0] = b"1"
    cfg["sha256"] = checksum(source)
    with pytest.raises(ValueError):
        prepare(source, root, cfg)
    assert not (root / "adamson").exists()


def test_source_manifest_and_cache_integrity(example):
    source, root, cfg, _ = example
    with pytest.raises(ValueError, match="checksum"):
        prepare(source, root, {**cfg, "sha256": "bad"})
    prepare(source, root, cfg)
    load_split(root, 1, cfg)
    with pytest.raises(ValueError, match="Incompatible"):
        prepare(source, root, {**cfg, "n_de": 1})
    cache = root / "adamson"
    with (cache / "x.npy").open("ab") as handle:
        handle.write(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load_split(root, 1, cfg)
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["folds"]["1"]["test"] = []
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible"):
        load_split(root, 1, cfg)
