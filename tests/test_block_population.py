import numpy as np
import pytest
import torch

from src.evaluation.pop_fm.epsilon.block_reconstruction import draw, inspection
from src.nn.pop_fm.epsilon.block_population import (
    BlockPopulation,
    BlockTree,
    fit_dictionary,
)


def small(q):
    rng = np.random.default_rng(34)
    x = rng.random((100, 40), dtype="f4")
    x[x < 0.54] = 0
    a = fit_dictionary(x.reshape(-1, q), 10)
    tree = BlockTree.load(a, "cpu")
    pc = {
        "loadings": np.linalg.qr(rng.standard_normal((40, 9)))[0],
        "location": rng.normal(size=40),
        "variance": np.arange(1, 10),
    }
    return BlockPopulation(pc, 9, tree, "cpu"), torch.as_tensor(x[:9]), a


@pytest.mark.parametrize("q", [2, 4])
def test_dictionary_centers_and_projection_recovery(q):
    g, x, a = small(q)
    code = g.encode(x)
    assert not code.marginal.numel()
    assert code.bytes_used() == 4 * g.size
    assert a["mass"].sum() == 4000 // q
    z = g.recover(code)
    assert inspection(g, z, x)["mismatch"] == 0
    order = g.project(x)[:, 0].argsort()
    support = g.support(z, len(x))
    expected = g.tree.centers[g.tree.encode(x[order])].reshape_as(x)
    torch.testing.assert_close(support, expected)
    assert torch.equal(support > 0, x[order] > 0)
    out = draw({"evaluation": {"seed": 150}}, g, z, len(x), [1, 2], 0, 1, 2)
    assert out["iid"].shape == (2, 9, 40)
    assert torch.isfinite(out["iid"]).all()
    torch.testing.assert_close(out["fixed"][0], expected)
    assert g.decode(code, support_size=9, cells=38, seed=11).shape == (38, 40)
    for c, l, r in zip(code, g.encode(x[:4]), g.encode(x[4:]), strict=True):
        torch.testing.assert_close(c, (l * 4 + r * 5) / 9, atol=1.0e-6, rtol=1.0e-6)


def test_unseen_detection_pattern():
    a = fit_dictionary([[0.3, 0], [0, 0.4]], 5)
    table = BlockTree.load(a, "cpu")
    v = table.centers[table.encode(torch.tensor([[0.3, 0.4]]))]
    torch.testing.assert_close(v, torch.tensor([[[0.3, 0.4]]]))
    with pytest.raises(ValueError):
        fit_dictionary([[-1, 0]], 5)
