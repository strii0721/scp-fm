"""Synthetic Norman H5AD checks for EXP_020 and EXP_021."""

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

from src.data.benchmarks import norman_biolord as nb
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def _categorical(obs, name, values):
    node = obs.create_group(name)
    cats, codes = np.unique(values, return_inverse=True)
    node["categories"] = cats.astype("S") if cats.dtype.kind == "U" else cats
    node["codes"] = codes


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "norman.h5ad"
    labels = np.array(
        [
            "ctrl",
            "ctrl+A",
            "B+ctrl",
            "ctrl",
            "C+ctrl",
            "A+B",
            "A+C",
            "A+G",
            "E+F",
            "ctrl+D",
            "ctrl",
            "B+G",
            "C+G",
            "ctrl",
        ]
    )
    # C appears only in validation. A+C is D1 in CellFlow and D2 in biolord.
    unseen = {
        "A+B": "combo_seen2",
        "A+C": "combo_seen2",
        "A+G": "combo_seen1",
        "E+F": "combo_seen0",
        "ctrl+D": "unseen_single",
    }
    names = ["A549_" + l + "_1+1" for l in labels]
    split = [
        "ood" if l in unseen else "test" if l in {"C+ctrl", "C+G"} else "train"
        for l in labels
    ]
    x = np.arange(len(labels) * 12, dtype=np.float32).reshape(-1, 12) / 17
    x[::2, 3] = 0
    with h5py.File(path, "w") as ad:
        mat = ad.create_group("X")
        mat.attrs["encoding-type"] = "csr_matrix"
        mat.attrs["shape"] = x.shape
        csr = csr_matrix(x)
        for key in ["data", "indptr", "indices"]:
            mat[key] = getattr(csr, key)
        obs = ad.create_group("obs")
        obs.attrs["_index"] = "cell_barcode"
        obs["cell_barcode"] = np.array([f"c{i}" for i in range(len(x))], dtype="S")
        _categorical(obs, "control", (labels == "ctrl").astype(int))
        _categorical(obs, "condition", labels)
        _categorical(obs, "condition_name", names)
        _categorical(obs, "split1", split)
        _categorical(obs, "subgroup1", [unseen.get(l, "Train/Val") for l in labels])
        var = ad.create_group("var")
        var.attrs["_index"] = "gene_id"
        var["gene_id"] = np.array([f"g{i}" for i in range(x.shape[1])], dtype="S")
        de = ad.create_group("uns/top_non_zero_de_20")
        for i, name in enumerate(names):
            if name not in de:
                de[name] = [f"g{i % 11}".encode(), b"g11"]
    return path, x


def _config(path, protocol):
    cfg = {
        "protocol": protocol,
        "sha256": checksum(path),
        "n_obs": 14,
        "n_vars": 12,
        "splits": [1],
    }
    if protocol == "cellflow":
        cfg.update(
            heldout_controls=2,
            control_seed=2024,
            test_conditions=[5],
            cellflow_sizes=[[5, 4, 7]],
        )
    else:
        cfg.update(n_de=2, de_key="top_non_zero_de_20", test_conditions=[4])
    return cfg


def test_cellflow_control_split_groups_and_pca_reference(source, tmp_path, monkeypatch):
    archive, x = source
    cfg = _config(archive, "cellflow")
    rows = {}

    def fit_pca(matrix, train, valid, test):
        np.testing.assert_array_equal(matrix, x)
        rows.update(train=train, valid=valid, test=test)
        return np.eye(12, 10, dtype=np.float32)

    monkeypatch.setattr(nb, "_fit_pca", fit_pca)
    nb.prepare(archive, tmp_path, cfg)
    split = nb.load_split(tmp_path, 1, cfg)
    controls, heldout = train_test_split([0, 3, 10, 13], test_size=2, random_state=2024)
    assert split.train["control"].tolist() == sorted(controls)
    assert split.heldout_controls.tolist() == sorted(heldout)
    assert set(split.train) == {"control", "ctrl+A", "B+ctrl", "B+G"}
    assert set(split.valid) == {"C+ctrl", "C+G"}
    assert set(split.test) == set(split.groups)
    assert split.groups == {
        "A+B": "D2",
        "A+C": "D1",
        "A+G": "D1",
        "E+F": "D0",
        "ctrl+D": "S",
    }
    assert rows["train"].tolist() == sorted([1, 2, 11, *controls])
    assert rows["valid"].tolist() == sorted([4, 12, *heldout])
    assert rows["test"].tolist() == sorted([5, 6, 7, 8, 9, *heldout])
    np.testing.assert_array_equal(split.pca, np.eye(12, 10))
    np.testing.assert_array_equal(split.eval_genes, np.arange(12))
    nb.prepare(archive, tmp_path, cfg)
    assert split.fingerprint == nb.load_split(tmp_path, 1, cfg).fingerprint
    with pytest.raises(ValueError, match="Incompatible"):
        nb.load_split(tmp_path, 1, {**cfg, "control_seed": 0})
    (tmp_path / "norman_biolord/pca_1.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        nb.load_split(tmp_path, 1, cfg)


def test_biolord_excludes_double_fit_and_uses_published_groups(source, tmp_path):
    archive, x = source
    cfg = _config(archive, "biolord")
    nb.prepare(archive, tmp_path, cfg)
    split = nb.load_split(tmp_path, 1, cfg)
    assert set(split.train) == {"control", "ctrl+A", "B+ctrl"}
    assert split.train["control"].tolist() == [0, 3, 10, 13]
    assert set(split.valid) == {"C+ctrl"}
    assert set(split.test) == set(split.groups)
    assert split.groups == {"A+B": "D2", "A+C": "D2", "A+G": "D1", "E+F": "D0"}
    assert not split.heldout_controls.size and split.pca is None
    np.testing.assert_array_equal(
        split.eval_genes, [[5, 11], [6, 11], [7, 11], [8, 11]]
    )
    np.testing.assert_array_equal(split.x, x)
    assert not split.x.flags.writeable


@pytest.mark.parametrize(
    "issue", ["checksum", "overlap", "subgroup", "marker", "control", "counts"]
)
def test_invalid_inputs_do_not_publish(source, tmp_path, issue):
    archive, _ = source
    cfg = _config(archive, "biolord")
    with h5py.File(archive, "r+") as ad:
        if issue == "overlap":
            ad["obs/split1/codes"][0] = ad["obs/split1/codes"][4]
        elif issue == "subgroup":
            ad["obs/subgroup1/codes"][6] = ad["obs/subgroup1/codes"][7]
        elif issue == "marker":
            ad["uns/top_non_zero_de_20/A549_A+C_1+1"][0] = b"bad"
        elif issue == "control":
            ad["obs/control/codes"][1] = 1
        elif issue == "counts":
            cfg["test_conditions"] = [3]
    cfg["sha256"] = "wrong" if issue == "checksum" else checksum(archive)
    with pytest.raises(ValueError):
        nb.prepare(archive, tmp_path, cfg)
    assert not (tmp_path / "norman_biolord").exists()
