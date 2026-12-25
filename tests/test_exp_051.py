from types import SimpleNamespace

import numpy as np
import torch

from src.evaluation.independent_spectrum import draw, midpoint_support
from src.evaluation.pop_diagnosis import rng


class TinyDecoder:
    def assign(self, z, ids, jitter):
        np.testing.assert_allclose(jitter, 0.5)
        return {"corrected": torch.tensor(np.stack([ids, ids**2], axis=1))}


def test_fixed_support_and_independently_drawn_indices():
    cfg = {"evaluation": {"seed": 500}}
    z = SimpleNamespace(
        marginal=torch.ones(2, 1, 2), probabilities=torch.tensor([0.5, 0.25, 0.25])
    )
    support = midpoint_support(TinyDecoder(), z, 8)
    assert support[:, 0].tolist() == [0, 0, 0, 0, 1, 1, 2, 2]
    y = draw(cfg, TinyDecoder(), z, 8, [11, 12], 0, 2, 3)
    torch.testing.assert_close(y["fixed"][0], support)
    assert y["iid"].shape == (2, 8, 2)
    for i, s in enumerate([11, 12]):
        expected = support[rng(cfg, 51, s, 0, 2, 3).integers(8, size=8)]
        torch.testing.assert_close(y["iid"][i], expected)


def test_midpoint_through_real_decoder():
    from src.nn.interval_code import Marginal
    from src.nn.spectral_population import SpectralPopulation

    r = np.random.default_rng(165)
    pc = {
        "loadings": np.linalg.qr(r.normal(size=(19, 15)))[0],
        "location": r.normal(size=19),
        "variance": np.arange(1, 16),
    }
    marg = Marginal(torch.tensor([[0.2, 0.4, 0.6, 0.8]] * 19), torch.ones(19, 4, 7))
    m = SpectralPopulation(marg, pc, 10, 15, "cpu")
    x = torch.tensor(r.random((10, 19), dtype="f4"))
    z = m.recover(m.encode(x))
    a = draw({"evaluation": {"seed": 11}}, m, z, 10, [11, 12], 0, 2, 3)
    assert a["fixed"].shape == (1, 10, 19)
    assert a["iid"].shape == (2, 10, 19)
    torch.testing.assert_close(x.sort(0).values.mean(0), a["fixed"][0].mean(0))
