import numpy as np
import torch

from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng
from src.nn.pop_fm.epsilon.block_population import (
    BlockPopulation,
    BlockTree,
    fit_dictionary,
)
from src.nn.pop_fm.epsilon.whole_blocks import ConditionModel


def test_full_condition_odd_gene_count_and_changing_controls():
    r = np.random.default_rng(76)
    x = r.random((8, 13), dtype="f4")
    x[x < 0.3] = 0
    tree = BlockTree.load(
        fit_dictionary(np.pad(x, ((0, 0), (0, 1))).reshape(-1, 2), 9), "cpu"
    )
    pc = {
        "location": x.mean(0),
        "loadings": np.linalg.qr(r.normal(size=(13, 8)))[0],
        "variance": np.ones(8),
    }
    net = BlockPopulation(pc, 8, tree, "cpu")
    cfg = {"evaluation": {"seed": 218}}
    fixed = ConditionModel(cfg, net, "full_fixed")
    iid = ConditionModel(cfg, net, "full_iid")
    a = torch.as_tensor(x)
    prev = None
    for z in [a, a.flip(1)]:
        code = net.encode(z)
        assert net.size == 2 * 9 * 10 + 9 * 7
        y = fixed.decode(code, len(x), 17, 0, 3)
        assert y.shape == a.shape
        if prev is not None:
            assert not torch.equal(prev, y)
        prev = y
        for i in range(2):
            out = iid.decode(code, len(x), 17, i, 3)
            torch.testing.assert_close(
                out, y[rng(cfg, 56, 17, i, 3).integers(8, size=8)]
            )
    other = BlockPopulation(pc, 4, tree, "cpu")
    assert other.support(other.recover(other.encode(a)), 8).shape == a.shape
