"""Synthetic Norman cells and Additive partitions, independent of the public ZIP."""

import hashlib
import json
import pickle
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data.norman import load_split, prepare

DOUBLES = ["A+B", "A+C", "A+D", "B+C", "B+D"]
LABELS = np.array(["ctrl", "A+ctrl", "ctrl+B", "C+ctrl", "D+ctrl", *DOUBLES, "ctrl"])
GENES = np.array(["other", "A", "B", "drop", "C", "D"])
X = np.arange(len(LABELS) * len(GENES), dtype=np.float32).reshape(len(LABELS), -1) / 17


def _folds():
    return [
        {"train": [t for t in DOUBLES if t != test], "test": [test]} for test in DOUBLES
    ]


def _archive(tmp_path, folds=None, h5ad=b"synthetic"):
    archive = tmp_path / "toy.zip"
    payload = pickle.dumps(_folds() if folds is None else folds, protocol=4)
    with ZipFile(archive, "w") as z:
        z.writestr("norman/norman.h5ad", h5ad)
        z.writestr("norman/split_results.pkl", payload)
    return archive, {
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "h5ad_sha256": hashlib.sha256(h5ad).hexdigest(),
        "splits_sha256": hashlib.sha256(payload).hexdigest(),
        "train_genes": 2,
        "eval_genes": 1,
        "splits": list(range(5)),
    }


class _Cells:
    def __init__(self, x, labels, genes):
        self.X = x
        self.obs = {"condition": labels, "control": labels == "ctrl"}
        self.var_names = genes
        self.obs_names = [f"cell_{i}" for i in range(len(labels))]
        self.var = {}

    def __getitem__(self, key):
        rows, cols = key
        return _Cells(
            self.X[rows][:, cols], self.obs["condition"][rows], self.var_names[cols]
        )

    def copy(self):
        return self


@pytest.fixture
def selections(monkeypatch):
    calls = []

    def select(data, n_top_genes, inplace):
        assert inplace
        calls.append((n_top_genes, data.obs["condition"].tolist()))
        # Global HVGs are 'other' and 'A', then two evaluation genes tie.
        data.var["highly_variable"] = np.arange(data.X.shape[1]) < 2

    sc = SimpleNamespace(
        read_h5ad=lambda path: _Cells(csr_matrix(X), LABELS, GENES),
        pp=SimpleNamespace(highly_variable_genes=select),
    )
    monkeypatch.setitem(sys.modules, "scanpy", sc)
    return calls


def test_norman_rows_and_features(tmp_path, selections):
    archive, cfg = _archive(tmp_path)
    root = tmp_path / "cache"
    prepare(archive, root, cfg)
    prepare(archive, root, cfg)
    assert selections == [(2, LABELS.tolist())] + [
        (1, ["ctrl", t, "ctrl"]) for t in DOUBLES
    ]
    directory = root / "norman"
    assert not (directory / "norman.h5ad").exists()
    with np.load(directory / "index.npz") as index:
        assert index["genes"].tolist() == ["other", "A", "B", "C", "D"]
        assert index["conditions"].tolist() == LABELS.tolist()
        assert index["cells"][3] == "cell_3"
    fingerprints = set()
    for i, target in enumerate(DOUBLES):
        split = load_split(root, i, cfg)
        assert isinstance(split.x, np.memmap) and not split.x.flags.writeable
        np.testing.assert_array_equal(split.x, X[:, [0, 1, 2, 4, 5]])
        assert split.eval_genes.tolist() == [0, 1]
        assert split.test.keys() == {target} and target not in split.train
        assert split.train["control"].tolist() == [0, 10]
        assert split.train["control+B"].tolist() == [2]
        assert split.test[target].tolist() == [i + 5]
        rows = np.concatenate([*split.train.values(), *split.test.values()])
        np.testing.assert_array_equal(np.sort(rows), np.arange(len(X)))
        assert len(split.fingerprint) == 64
        fingerprints.add(split.fingerprint)
    assert len(fingerprints) == 5
    with pytest.raises(ValueError, match="Unknown"):
        load_split(root, -1, cfg)
    with pytest.raises(ValueError, match="Incompatible"):
        load_split(root, 0, dict(cfg, train_genes=1))
    with (directory / "x.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        prepare(archive, root, cfg)


@pytest.mark.parametrize("field", ["archive_sha256", "h5ad_sha256", "splits_sha256"])
def test_norman_checksums(tmp_path, field):
    archive, cfg = _archive(tmp_path)
    cfg[field] = "a" * 64
    root = tmp_path / "cache"
    with pytest.raises(ValueError, match="checksum"):
        prepare(archive, root, cfg)
    assert not list(root.iterdir())


def test_norman_rejects_pickle_objects(tmp_path):
    archive, cfg = _archive(tmp_path, folds=[int])
    with pytest.raises(ValueError, match="Unsafe"):
        prepare(archive, tmp_path / "cache", cfg)


@pytest.mark.parametrize(
    "error", ["overlap", "duplicate", "missing", "extra", "missing_split"]
)
def test_norman_rejects_invalid_folds(tmp_path, selections, error):
    folds = _folds()
    if error == "overlap":
        folds[1]["train"].append("A+C")
    elif error == "duplicate":
        folds[1]["test"].append("A+C")
    elif error == "missing":
        folds[1]["train"].pop()
    elif error == "extra":
        folds[1]["train"].append("control")
    else:
        folds.pop()
    archive, cfg = _archive(tmp_path, folds)
    root = tmp_path / "cache"
    with pytest.raises(ValueError, match="Additive"):
        prepare(archive, root, cfg)
    assert not selections and not list(root.iterdir())


def test_norman_rejects_modified_split_manifest(tmp_path, selections):
    archive, cfg = _archive(tmp_path)
    prepare(archive, tmp_path, cfg)
    path = tmp_path / "norman/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["folds"][0]["test"] = ["control"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible"):
        load_split(tmp_path, 0, cfg)


def test_scanpy_synthetic_h5ad(tmp_path):
    sc = pytest.importorskip("scanpy")
    labels = np.repeat(LABELS, 8)
    x = np.log1p(np.random.default_rng(2).poisson(2, size=(len(labels), 80))).astype(
        np.float32
    )
    data = sc.AnnData(
        X=csr_matrix(x),
        obs={"control": (labels == "ctrl").astype(int), "condition": labels},
    )
    data.var_names = [*GENES, *(f"other_{i}" for i in range(80 - len(GENES)))]
    raw = tmp_path / "synthetic.h5ad"
    data.write_h5ad(raw)
    archive, cfg = _archive(tmp_path, h5ad=raw.read_bytes())
    cfg.update(train_genes=40, eval_genes=15)
    prepare(archive, tmp_path, cfg)
    split = load_split(tmp_path, 0, cfg)
    sc.pp.highly_variable_genes(data, n_top_genes=40)
    keep = data.var["highly_variable"] | data.var_names.isin(["A", "B", "C", "D"])
    np.testing.assert_array_equal(split.x, x[:, keep])
    reference = data[np.isin(labels, ["ctrl", "A+B"]), keep].copy()
    sc.pp.highly_variable_genes(reference, n_top_genes=15)
    np.testing.assert_array_equal(
        split.eval_genes, np.flatnonzero(reference.var["highly_variable"])
    )
