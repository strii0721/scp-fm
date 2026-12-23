"""Build and verify a shared train/test dataset without fitting any model."""

import json

import h5py
import numpy as np
import pytest

from src.cli.pop_dataset import prepare
from src.data.pop_partitions import PopulationFold
from src.evaluation.pop_mmd import fit_bandwidths
from src.utils.config import load_config


def small_dataset(tmp_path):
    cfg = load_config("configs/preprocess/pop_fm_dataset.yaml")
    path = tmp_path / "raw.h5"
    labels = np.repeat(["non-targeting", "a", "b", "c", "d", "e", "f"], [40] + [20] * 6)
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
        folds=3,
        expected_folds=[[2], [2], [2]],
        expected_training=[4, 4, 4],
        targets_per_fold=2,
        expected_targets=6,
        expected_genes=7,
        train_min_cells=4,
        target_min_cells=16,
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
    for i, case in enumerate(manifest["cases"]):
        part = PopulationFold.load(root, manifest, case, "toy")
        assert len(part.train) == 5 and len(part.test) == 2
        assert set(part.test) == set(part.draws)
        train = np.sort(np.concatenate(list(part.train.values())))
        test = np.concatenate(list(part.test.values()))
        assert not np.intersect1d(train, test).size
        np.testing.assert_allclose(
            part.statistics["mean"], x[train].mean(axis=0), atol=1e-5
        )
        np.testing.assert_array_equal(
            part.statistics["selected"],
            np.argsort(-x[train].var(axis=0, dtype=np.float64))[:4],
        )
        np.testing.assert_allclose(
            part.statistics["mmd_bandwidths"],
            fit_bandwidths(x, [train], seed=[12121, i, 0], scales=[0.5, 1, 2]),
        )
        for label, draws in part.draws.items():
            assert draws.shape == (2, 6, 4) and np.isin(draws, part.test[label]).all()
    (tmp_path / "raw.h5").unlink()
    (tmp_path / "cache/toy.npy").unlink()
    assert prepare(cfg, verify_only=True) == manifest
    cfg["evaluation"]["seed"] += 1
    with pytest.raises(ValueError, match="Incompatible"):
        prepare(cfg, verify_only=True)
    cfg["evaluation"]["seed"] -= 1
    (root / "sampling/toy/B1.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid dataset file"):
        prepare(cfg, verify_only=True)


def test_failed_build_does_not_publish(tmp_path):
    cfg = small_dataset(tmp_path)
    cfg["preprocess"]["expected_training"] = [6, 6, 6]
    with pytest.raises(ValueError, match="Invalid fold counts"):
        prepare(cfg)
    assert not (tmp_path / "pop_fm").exists()
