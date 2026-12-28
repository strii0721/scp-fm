"""Build and verify a shared train/test dataset without fitting any model."""

import json

import h5py
import numpy as np
import pytest

from src.cli.pop_fm.data.pop_dataset import prepare
from src.data.pop_fm.pop_partitions import PopulationData
from src.evaluation.pop_fm.metrics.pop_mmd import fit_bandwidths
from src.utils.config import load_config


def small_dataset(tmp_path):
    cfg = load_config("configs/preprocess/pop_fm_dataset.yaml")
    path = tmp_path / "raw.h5"
    labels = np.repeat(
        ["non-targeting", "a", "b", "c", "d", "e", "f"], [40, 16, 16, 16, 16, 28, 28]
    )
    with h5py.File(path, "w") as f:
        f["X"] = np.random.default_rng(1).integers(0, 12, size=(160, 7))
        f["var/gene_id"] = np.asarray([f"gene_{i}" for i in range(7)], dtype="S")
        f["obs/gene"] = labels.astype("S")
        f["obs/gene_id"] = labels.astype("S")
        f["obs/cell_barcode"] = np.asarray([f"cell{i}" for i in range(160)], dtype="S")
        f["obs/gem_group"] = np.full(160, b"batch")
    cfg["preprocess"].update(
        output_root=str(tmp_path / "cache"),
        datasets=[{"name": "toy", "raw_path": str(path)}],
        validation_fraction=0.25,
        expected_conditions={"toy": [0, 0, 3, 1, 2]},
        expected_targets={"fit": 3, "validation": 1, "test": 2},
        expected_genes=7,
        train_min_cells=4,
        target_min_cells=24,
        pca_iterations=3,
        pca_oversamples=3,
    )
    cfg["cells"] = 4
    cfg["evaluation"].update(
        genes=4, components=2, directions=5, rounds=6, reconstruction_rounds=2
    )
    cfg["runtime"]["output_root"] = str(tmp_path / "pop_fm")
    return cfg


def test_prepare_train_test(tmp_path):
    cfg = small_dataset(tmp_path)
    root = tmp_path / "pop_fm"
    manifest = prepare(cfg)
    assert prepare(cfg) == manifest
    assert json.loads((root / "data/manifest.json").read_text()) == manifest
    with np.load(root / "data/toy/rows.npz") as ids:
        assert set(ids.files) == {"labels", "batches", "barcodes", "train", "test"}
    x = np.load(tmp_path / "cache/toy.npy")
    part = PopulationData.load(root, manifest["datasets"][0])
    assert len(part.fit) == 4 and len(part.validation) == 2 and len(part.test) == 2
    assert set(part.test) == set(part.draws) == {"e", "f"}
    fit = np.sort(np.concatenate(list(part.fit.values())))
    val = np.concatenate(list(part.validation.values()))
    test = np.concatenate(list(part.test.values()))
    assert len(np.unique(np.r_[fit, val, test])) == len(fit) + len(val) + len(test)
    with np.load(root / "data/toy/rows.npz") as ids:
        np.testing.assert_array_equal(
            np.flatnonzero(ids["train"]), np.sort(np.r_[fit, val])
        )
        np.testing.assert_array_equal(np.flatnonzero(ids["test"]), np.sort(test))
    np.testing.assert_allclose(part.statistics["mean"], x[fit].mean(axis=0), atol=1e-5)
    np.testing.assert_array_equal(
        part.statistics["selected"],
        np.argsort(-x[fit].var(axis=0, dtype=np.float64))[:4],
    )
    np.testing.assert_allclose(
        part.statistics["mmd_bandwidths"],
        fit_bandwidths(x, [fit], seed=[12121, 0], scales=[0.5, 1, 2]),
    )
    for label, draws in part.draws.items():
        assert draws.shape == (2, 6, 4) and np.isin(draws, part.test[label]).all()
    stamp = tmp_path / "cache/toy.json"
    stamp.unlink()
    assert prepare(cfg) == manifest
    assert not stamp.exists()
    with (tmp_path / "cache/toy.npy").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="Unverified replica"):
        prepare(cfg)
    (tmp_path / "raw.h5").unlink()
    (tmp_path / "cache/toy.npy").unlink()
    assert prepare(cfg, verify_only=True) == manifest
    cfg["evaluation"]["seed"] += 1
    with pytest.raises(ValueError, match="Incompatible"):
        prepare(cfg, verify_only=True)
    cfg["evaluation"]["seed"] -= 1
    (root / "sampling/toy.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid dataset file"):
        prepare(cfg, verify_only=True)


def test_failed_build_does_not_publish(tmp_path):
    cfg = small_dataset(tmp_path)
    cfg["preprocess"]["expected_conditions"]["toy"][0] = 1
    with pytest.raises(ValueError, match="Unexpected condition counts"):
        prepare(cfg)
    assert not (tmp_path / "pop_fm").exists()
