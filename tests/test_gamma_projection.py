import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.nn.pop_fm.gamma.projection import ProjectionModel
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def test_projection_inference(tmp_path):
    r = np.random.default_rng(32)
    genes = [str(i) for i in range(28)]
    np.savez(
        tmp_path / "basis.npz",
        genes=genes,
        centers=np.array([[0.2, 0.4, 0.6, 0.8]] * 28, dtype="f4"),
        templates=np.ones((28, 4, 7), dtype="f4"),
    )
    (tmp_path / "mixture.json").write_text(
        json.dumps({"fit_cells": 56, "basis": checksum(tmp_path / "basis.npz")})
    )
    np.savez(
        tmp_path / "projection.npz",
        genes=genes,
        loadings=np.linalg.qr(r.normal(size=(28, 14)))[0],
        location=r.normal(size=28),
        variance=np.arange(1, 15),
    )
    (tmp_path / "projection.json").write_text(
        json.dumps(
            {
                "training_rows": 56,
                "rank": 14,
                "checksum": checksum(tmp_path / "projection.npz"),
            }
        )
    )
    m = ProjectionModel(tmp_path, tmp_path, width=8)
    x = r.random((8, 28), dtype="f4")
    x[:, 4] = 0
    z = m.encode(x, genes=genes)
    y = m.decode(z, cells=7, seed=7)
    assert z.bytes_used == sum(a.numel() * a.element_size() for a in z.moments)
    assert y.shape == (7, 28) and torch.all(y[:, 4] == 0)
    torch.testing.assert_close(y, m.decode(z, cells=7, seed=7))
    with pytest.raises(ValueError):
        m.encode(x, genes=list(reversed(genes)))
    with pytest.raises(ValueError):
        m.decode(replace(z, model_id=("", "", 0)), cells=7, seed=7)
    with pytest.raises(ValueError):
        m.decode(
            replace(z, moments=z.moments._replace(gram=z.moments.gram.float())),
            cells=7,
            seed=7,
        )
    with pytest.warns(RuntimeWarning):
        m.encode(np.concatenate([x, x]), genes=genes)
    with pytest.raises(ValueError):
        m.encode(-x, genes=genes)
