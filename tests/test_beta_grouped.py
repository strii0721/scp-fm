import json

import numpy as np
import pytest
import torch

from src.nn.pop_fm.beta.grouped.fit_interval import pc_basis
from src.nn.pop_fm.beta.grouped.model import GroupedModel
from src.nn.pop_fm.shared.interval_code import fit_tables
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def test_standalone_grouped_model(tmp_path):
    rng = np.random.default_rng(803)
    x = rng.random((100, 23), dtype="f4")
    x[x < 0.25] = 0
    x[:, 0] = 0
    basis = {**fit_tables(x, [4], 16)[4], **pc_basis(x, [x], 153, "cpu")}
    path = tmp_path / "basis.npz"
    genes = [f"gene{i}" for i in range(x.shape[1])]
    np.savez_compressed(path, **basis, genes=genes)
    info = {"cuts": [0.6, 1.1, 1.6], "basis": checksum(path)}
    meta = tmp_path / "mixture.json"
    meta.write_text(json.dumps(info))
    codec = GroupedModel(tmp_path)
    code = codec.encode(x, genes=genes)
    assert code.matrix.shape == codec.shape
    assert code.matrix.numel() == 4 * (8 * len(genes) + 153)
    assert codec.encode(x[:1], genes=genes).matrix.shape == code.matrix.shape
    for sampling in ("independent", "stratified"):
        out = codec.decode(code, cells=301, sampling=sampling, seed=4)
        assert out.shape == (301, 23) and (out[:, 0] == 0).all()
        torch.testing.assert_close(
            out, codec.decode(code, cells=301, sampling=sampling, seed=4)
        )
        assert not torch.equal(
            out, codec.decode(code, cells=301, sampling=sampling, seed=3)
        )
    with pytest.raises(ValueError):
        codec.encode(x, genes=genes[::-1])
    with pytest.raises(ValueError):
        codec.encode(-x, genes=genes)
    with pytest.raises(ValueError):
        codec.decode(code, cells=1, sampling="auto", seed=0)
    with pytest.raises(ValueError):
        codec.decode(code, cells=0, sampling="independent", seed=4)
    info["cuts"] = [1.0, 2.0, 3.0]
    meta.write_text(json.dumps(info))
    b = GroupedModel(tmp_path)
    with pytest.raises(ValueError):
        b.decode(code, cells=1, sampling="stratified", seed=0)
    info["basis"] = "wrong"
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        GroupedModel(tmp_path)
