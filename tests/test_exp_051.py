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
    z = SimpleNamespace(probabilities=torch.tensor([0.5, 0.25, 0.25]))
    support = midpoint_support(TinyDecoder(), z, 8)
    assert support[:, 0].tolist() == [0, 0, 0, 0, 1, 1, 2, 2]
    y = draw(cfg, TinyDecoder(), z, 8, [11, 12], 0, 2, 3)
    torch.testing.assert_close(y["fixed"][0], support)
    assert y["iid"].shape == (2, 8, 2)
    for i, s in enumerate([11, 12]):
        expected = support[rng(cfg, 51, s, 0, 2, 3).integers(8, size=8)]
        torch.testing.assert_close(y["iid"][i], expected)
