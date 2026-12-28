import numpy as np
import torch

from src.evaluation.pop_fm.epsilon.block_retrieval import (
    distances,
    prefix_codes,
    summarize,
)
from src.nn.pop_fm.epsilon.block_population import (
    BlockPopulation,
    BlockTree,
    fit_dictionary,
)


def test_prefix_equivalence_and_retrieval():
    r = np.random.default_rng(555)
    pc = {
        "loadings": np.linalg.qr(r.normal(size=(20, 15)))[0],
        "location": r.normal(size=20),
        "variance": np.arange(1, 16),
    }
    tree = BlockTree.load(fit_dictionary(r.random((160, 4), dtype="f4"), 8), "cpu")
    m = BlockPopulation(pc, 10, tree, "cpu")
    x = r.random((80, 20), dtype="f4")
    x[x < 0.45] = 0
    x = torch.tensor(x).reshape(8, 10, -1)
    for k, a in prefix_codes(m, x, [2, 5, 9, 10]).items():
        expected = torch.stack(
            [torch.cat([t.double().flatten() for t in m.encode(q[:k])]) for q in x]
        )
        torch.testing.assert_close(a, expected, atol=1.0e-6, rtol=1.0e-4)
        torch.testing.assert_close(
            torch.tensor(distances(a)),
            (expected[:4, None] - expected[None, 4:]).square().sum(2),
            rtol=1.0e-5,
            atol=1.0e-5,
        )
    d = summarize({(0, "a"): np.eye(3), (0, "b"): np.eye(2)}, 100, 42)
    np.testing.assert_allclose([d["recall"], d["random"]], [1.0, (1 / 3 + 1 / 2) / 2])
