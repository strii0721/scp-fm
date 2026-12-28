import numpy as np
import pytest
import torch

from src.cli.pop_fm.epsilon.aligned_reconstruction import (
    make_model,
    mean_contrast,
    relative_diagnostics,
)
from src.nn.pop_fm.epsilon.restore_blocks import PopFMBlocks


def test_matched_precision_and_order():
    x = np.random.default_rng(31).random((60, 20), dtype="f4")
    x[x < 0.3] = 0
    genes = np.arange(20).astype("U")
    fit = PopFMBlocks.fit(
        x,
        genes=genes,
        conditions=np.arange(60) % 10,
        config={"capacity": 12, "depth": 10, "fit_block": 12, "seed": 11},
    )
    pop = torch.tensor(x[:11])
    a, b = make_model(fit, 32, "cpu"), make_model(fit, 64, "cpu")
    p, q = a.encode(pop), b.encode(pop)
    assert torch.equal(p.cross, q.cross.float())
    assert torch.equal(p.gram, q.gram) and torch.equal(p.weighted, q.weighted)
    assert q.bytes_used() - p.bytes_used() == 4 * p.cross.numel()
    assert p.bytes_used() == fit.code_bytes
    with pytest.raises(ValueError):
        make_model(fit, 16, "cpu")
    order = b.project(pop)[:, 0].argsort(stable=True)
    out, info = relative_diagnostics(b, q, pop, order)
    assert info["wrong"] == 0 and info["absent"] == 0
    assert out.shape == pop.shape
    d = mean_contrast(
        [{"x": 0, "y": 1}, {"x": 1, "y": 1}],
        "x",
        "y",
        np.array([[0, 0], [1, 1], [1, 0]]),
    )
    assert d["delta"] == -0.5 and d["lo"] < d["delta"] < d["hi"]
