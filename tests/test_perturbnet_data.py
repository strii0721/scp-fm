"""Synthetic checks for PerturbNet's matrix, holdouts and Table 4 cohort."""

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data import perturbnet as pn
from src.preprocess.pop_fm_preprocess import checksum


@pytest.fixture
def source(tmp_path):
    archive = tmp_path / "norman.h5ad"
    tr = ["A/ctrl", "B/ctrl", "C/ctrl", "A/B", "B/D", "D/C"]
    te = ["P/ctrl", "A/T", "A/D", "E/F"]
    labels = ["ctrl", "T/ctrl"] + tr * 3 + te * 2 + te[:3] * 6
    n = len(labels)
    # Removed T/ctrl must not contribute to the published seen-gene sets.
    removed = np.arange(n) < 2
    x = np.arange(n * 4, dtype=np.float32).reshape(n, 4) % 13
    with h5py.File(archive, "w") as data:
        data["X"] = np.full_like(x, -1)
        node = data.create_group("layers/counts")
        node.attrs["encoding-type"] = "csr_matrix"
        node.attrs["shape"] = x.shape
        csr = csr_matrix(x)
        for key in ("data", "indptr", "indices"):
            node[key] = getattr(csr, key)
        obs = data.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs["_index"] = np.arange(n).astype("S")
        obs["if_remove"] = np.where(removed, b"remove", b"keep")
        obs["perturb_string"] = np.asarray(labels, dtype="S")
        obs["num_gene_perturbed"] = [
            sum(g != "ctrl" for g in k.split("/")) for k in labels
        ]
        obs["1st_ge_selected_holdout"] = np.where(
            np.isin(labels, te), b"test", b"train"
        )
        var = data.create_group("var")
        var.attrs["_index"] = "_index"
        var["_index"] = [b"G2", b"G0", b"G3", b"G1"]
        ranks = np.empty(3, dtype=[(k, "S8") for k in te])
        for i, k in enumerate(te):
            ranks[k] = [f"G{i}", f"G{(i + 1) % 4}", f"G{(i + 2) % 4}"]
        data["uns/rank_genes_groups_t_test/names"] = ranks
    cfg = {
        "protocol": "perturbnet",
        "sha256": checksum(archive),
        "n_obs": n,
        "n_kept": n - 2,
        "n_vars": 4,
        "de_key": "rank_genes_groups_t_test",
        "n_de": 2,
        "splits": [1],
        "test_conditions": [4],
        "table4_conditions": [3],
        "split_seed": 6427,
        "validation_fraction": 0.1,
        "reference_seed": 2023,
        "max_reference_cells": 5,
        "target_sum": 10000,
    }
    return archive, cfg, x, np.asarray(labels)


def test_counts_and_original_indices(source, tmp_path):
    path, cfg, x, labels = source
    pn.prepare(path, tmp_path, cfg)
    data = pn.load_split(tmp_path, 1, cfg)
    assert not data.x.flags.writeable
    np.testing.assert_allclose(
        data.x[2:], np.log1p(10000 * x[2:] / x[2:].sum(1)[:, None]), rtol=1e-6
    )
    assert not np.any(data.x[:2])
    assert not set(data.train) & set(data.valid)
    assert not (set(data.train) | set(data.valid)) & set(data.test)
    assert len(data.train) == 4 and len(data.valid) == 2
    assert sum("ctrl" in k for k in data.valid) == 1
    for pools in (data.train, data.valid, data.test):
        for k, v in pools.items():
            assert (v >= 2).all() and np.all(labels[v] == k)
    np.testing.assert_array_equal(data.eval_genes, [[0, 2], [3, 0], [2, 1], [1, 3]])
    assert data.table4 == {"P/ctrl", "A/D", "E/F"}
    assert "A/T" in data.test
    pn.prepare(path, tmp_path, cfg)
    assert data.fingerprint == pn.load_split(tmp_path, 1, cfg).fingerprint


def test_authors_deterministic_reference_sampling(source, tmp_path):
    path, cfg, _, labels = source
    pn.prepare(path, tmp_path, cfg)
    data = pn.load_split(tmp_path, 1, cfg)
    rng = np.random.RandomState(2023)
    train_size = sum(
        len(rows) for pools in (data.train, data.valid) for rows in pools.values()
    )
    test_idx = np.flatnonzero(np.isin(labels, list(data.test)))
    for name in sorted(data.test):
        ids = np.flatnonzero(labels[test_idx] == name)
        if len(ids) > 5:
            ids = rng.choice(ids, 5, replace=False)
        np.testing.assert_array_equal(data.test[name], test_idx[ids])
        rng.choice(range(train_size), len(ids), replace=True)
    with pytest.raises(ValueError, match="Incompatible"):
        pn.load_split(tmp_path, 1, {**cfg, "reference_seed": 11})
    (tmp_path / "perturbnet/index.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        pn.load_split(tmp_path, 1, cfg)


@pytest.mark.parametrize("error", ["roles", "flags", "de", "count", "zero", "checksum"])
def test_reject_corrupt_source(source, tmp_path, error):
    path, cfg, _, _ = source
    with h5py.File(path, "r+") as f:
        if error == "roles":
            f["obs/1st_ge_selected_holdout"][2] = b"test"
        elif error == "flags":
            f["obs/if_remove"][0] = b"keep"
        elif error == "de":
            d = f["uns/rank_genes_groups_t_test/names"]
            v = d[:]
            v["A/D"][0] = b"NONE"
            d[:] = v
        elif error == "count":
            cfg["table4_conditions"] = [4]
        elif error == "zero":
            ptr = f["layers/counts/indptr"][:]
            f["layers/counts/data"][ptr[2] : ptr[3]] = 0
    cfg["sha256"] = checksum(path) if error != "checksum" else "-"
    with pytest.raises(ValueError):
        pn.prepare(path, tmp_path, cfg)
    assert not (tmp_path / "perturbnet").exists()
