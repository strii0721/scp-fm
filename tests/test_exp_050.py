import numpy as np
import torch

from src.evaluation.spectral_retrieval import distances, prefix_codes, summarize
from src.nn.interval_code import Marginal
from src.nn.spectral_population import SpectralPopulation


def test_prefix_equivalence_and_retrieval():
    r = np.random.default_rng(555)
    pc = {
        "loadings": np.linalg.qr(r.normal(size=(19, 15)))[0],
        "location": r.normal(size=19),
        "variance": np.arange(1, 16),
    }
    marg = Marginal(torch.tensor([[0.2, 0.4, 0.6, 0.8]] * 19), torch.ones(19, 4, 7))
    m = SpectralPopulation(marg, pc, 10, 15, "cpu")
    x = r.random((80, 19), dtype="f4")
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
