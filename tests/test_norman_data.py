"""Synthetic Norman cells and Additive partitions, independent of the public ZIP."""

import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data.benchmarks.norman import _verify_genes, load_split, prepare
from src.utils.config import load_config

DOUBLES = ["A+B", "A+C", "A+D", "B+C", "B+D"]
LABELS = np.array(["ctrl", "A+ctrl", "ctrl+B", "C+ctrl", "D+ctrl", *DOUBLES, "ctrl"])
GENES = np.array(["other", "A", "B", "drop", "C", "D"])
X = np.arange(len(LABELS) * len(GENES), dtype=np.float32).reshape(len(LABELS), -1) / 17


def _folds():
    return [
        {"train": [t for t in DOUBLES if t != test], "test": [test]} for test in DOUBLES
    ]


def _gene_reference(tmp_path, ids, names, initial, tests):
    ref = tmp_path / "genes.tsv"
    rows = np.column_stack((ids, names, initial, *tests))
    np.savetxt(ref, rows, fmt="%s", delimiter="\t", header="synthetic genes")
    return {"path": str(ref), "sha256": hashlib.sha256(ref.read_bytes()).hexdigest()}


def _archive(tmp_path, folds=None, h5ad=b"synthetic"):
    archive = tmp_path / "toy.zip"
    payload = pickle.dumps(_folds() if folds is None else folds, protocol=4)
    with ZipFile(archive, "w") as z:
        z.writestr("norman/norman.h5ad", h5ad)
        z.writestr("norman/split_results.pkl", payload)
    ids = [0, 1, 2, 4, 5]
    mask = [1, 1, 0, 0, 0]
    return archive, {
        "gene_reference": _gene_reference(tmp_path, ids, GENES[ids], mask, [mask] * 5),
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
    sc.pp.highly_variable_genes(data, n_top_genes=40)
    keep = data.var["highly_variable"] | data.var_names.isin(["A", "B", "C", "D"])
    masks = []
    for target in DOUBLES:
        reference = data[np.isin(labels, ["ctrl", target]), keep].copy()
        sc.pp.highly_variable_genes(reference, n_top_genes=15)
        masks.append(reference.var["highly_variable"].to_numpy(dtype=int))
    cfg["gene_reference"] = _gene_reference(
        tmp_path,
        np.flatnonzero(keep),
        data.var_names[keep],
        data.var["highly_variable"][keep].to_numpy(dtype=int),
        masks,
    )
    prepare(archive, tmp_path, cfg)
    for i, mask in enumerate(masks):
        split = load_split(tmp_path, i, cfg)
        np.testing.assert_array_equal(split.x, x[:, keep])
        np.testing.assert_array_equal(split.eval_genes, np.flatnonzero(mask))


def test_exp_019_gene_reference():
    cfg = load_config("configs/experiments/exp_019.yaml")["norman"]
    path = Path(cfg["gene_reference"]["path"])
    table = np.loadtxt(path, dtype=str, delimiter="\t", skiprows=1, comments=None)
    cols = table[:, 0].astype(int)
    genes = table[:, 1].copy()
    mask = table[:, 2].astype(int)
    assert np.all(np.diff(cols) > 0)
    assert len(genes) == len(set(genes)) == 5029
    assert mask.sum() == cfg["train_genes"] == 5000
    folds = [
        {"eval_genes": np.flatnonzero(table[:, i + 3] == "1")} for i in cfg["splits"]
    ]
    assert all(len(f["eval_genes"]) == cfg["eval_genes"] == 1000 for f in folds)
    assert len({tuple(f["eval_genes"]) for f in folds}) == 5
    _verify_genes(cfg, cols, genes, mask, folds)
    with pytest.raises(ValueError, match="column order"):
        _verify_genes(cfg, cols, genes[::-1], mask, folds)
    with pytest.raises(ValueError, match="column order"):
        _verify_genes(cfg, cols + 1, genes, mask, folds)
    with pytest.raises(ValueError, match="Initial"):
        _verify_genes(cfg, cols, genes, np.roll(mask, 1), folds)
    folds[1], folds[2] = folds[2], folds[1]
    with pytest.raises(ValueError, match="split 1"):
        _verify_genes(cfg, cols, genes, mask, folds)


def test_corrupt_gene_table_stops_cached_run(tmp_path, selections):
    archive, cfg = _archive(tmp_path)
    prepare(archive, tmp_path, cfg)
    Path(cfg["gene_reference"]["path"]).write_text("different genes")
    with pytest.raises(ValueError, match="reference checksum"):
        load_split(tmp_path, 0, cfg)
