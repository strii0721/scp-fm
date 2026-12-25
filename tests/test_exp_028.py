import h5py
import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from src.data.primeflow import groups_for, jiang_roles, matrix_from_csr, norman_roles
from src.data.registered import Population


def test_official_split_logic():
    labels = np.array(["c"] * 10 + ["A", "B"] + [f"A+{i}" for i in range(10)])
    roles = norman_roles(labels, "c", 42, 0.7)
    assert np.bincount(roles[:10]).tolist() == [5, 2, 3]
    assert not roles[10:12].any()
    assert np.bincount(roles[12:]).tolist() == [3, 3, 4]
    together = norman_roles(np.repeat(labels, 2), "c", 42, 0.7)
    np.testing.assert_array_equal(together[20:], np.repeat(roles[10:], 2))


def test_csv_join_and_covariates(tmp_path):
    p = tmp_path / "split.csv"
    p.write_text("a,test\nb,train\nc,test\nd,test\ne,test\n")
    roles = jiang_roles(["b", "a", "c", "d", "e"], p)
    assert roles.tolist() == [0, 2, 2, 2, 2]
    parts = groups_for(
        ["X", "X", "X", "c", "c"], [["line"] * 5, list("acbcb")], roles, "c"
    )
    assert set(parts[2]) == {"line::b::X", "line::c::X"}
    assert parts[3]["line::b"].tolist() == [4]
    with pytest.raises(ValueError):
        jiang_roles(["a", "b", "c", "d", "f"], p)


def test_csr_and_validation_cache(tmp_path):
    x = np.arange(28, dtype=np.float32).reshape(7, 4)
    matrix = csr_matrix(x.astype(np.float64))
    with h5py.File(tmp_path / "a.h5", "w") as g:
        g.attrs["shape"] = x.shape
        g.attrs["encoding-type"] = "csr_matrix"
        for k in ["indptr", "indices", "data"]:
            g[k] = getattr(matrix, k)
        matrix_from_csr(g, tmp_path / "x.npy", x.shape, chunk=3)
    pop = Population.__new__(Population)
    pop.x = np.load(tmp_path / "x.npy")
    np.testing.assert_array_equal(pop.x, x)
    pop.split = 1
    pop.cfg = {"datasets": {1: {"cache_on_gpu": False, "cache_validation": True}}}
    pop._device_x = None
    pop.validation = np.asarray([[[2, 1, -1], [5, 6, 4]], [[1, 2, -1], [6, 5, 0]]])
    for ref, ((view, idx, _), _) in zip(
        pop.validation, pop.batches(pop.validation, torch.device("cpu")), strict=True
    ):
        np.testing.assert_array_equal(idx < 0, ref < 0)
        np.testing.assert_array_equal(
            view._device_x[idx.clamp_min(0)], x[ref.clip(min=0)]
        )
    assert pop._device_x is None
