import numpy as np
import torch

from src.cli.projection_shape import decomposition, gaussian, project


def test_separable_pieces_and_clipped_zero():
    x = torch.tensor([[-1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [2.0, 0.0, 0.0]])
    p = project(x, torch.eye(3))
    sc, sh, t, d = decomposition(p, p * 2)
    np.testing.assert_allclose([sc, sh], [t, 0], atol=1.0e-12)
    normal = gaussian(p)
    sc, sh, t, d = decomposition(p, normal)
    np.testing.assert_allclose([sc, sh], [0, t], atol=1.0e-12)
    assert t > 0 and d < 1.0e-10
