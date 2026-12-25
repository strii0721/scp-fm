import numpy as np
import torch

from src.cli.fit_interval import pc_basis
from src.evaluation.fixed_retrieval import distances, prefix_codes, summarize
from src.nn.interval_code import fit_tables
from src.nn.population_sampler import GroupSampler, full_experts


def test_prefix_equivalence_and_retrieval():
    x = np.random.default_rng(335).random((80, 19), dtype="f4")
    x[x < 0.45] = 0
    basis = {**fit_tables(x, [4], 16)[4], **pc_basis(x, [x], 45, "cpu")}
    m = GroupSampler(
        {}, basis, [0.9, 1.2, 1.45], full_experts({}, basis, 4, "cpu"), "cpu", False
    )
    x = torch.tensor(x).reshape(8, 10, -1)
    for k, a in prefix_codes(m, x, [2, 5, 9, 10]).items():
        expected = torch.stack(
            [torch.cat([t.flatten() for t in m.encode(q[:k])]) for q in x]
        )
        torch.testing.assert_close(expected, a, atol=1.0e-6, rtol=1.0e-4)
        torch.testing.assert_close(
            torch.tensor(distances(a)),
            (expected[:4, None].double() - expected[None, 4:].double()).square().sum(2),
            rtol=1.0e-5,
            atol=1.0e-5,
        )
    d = summarize({(0, "a"): np.eye(3), (0, "b"): np.eye(2)}, 100, 42)
    np.testing.assert_allclose([d["recall"], d["random"]], [1.0, (1 / 3 + 1 / 2) / 2])
