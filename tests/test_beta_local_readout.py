import numpy as np

from src.nn.pop_fm.beta.local import centered
from src.nn.pop_fm.beta.local.readout import complete


def test_restored_moments():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(128, 49))
    x -= x.mean(0)
    x[:, 7:] += x[:, :7] @ rng.normal(size=(7, 42))
    c = centered(x)[1]
    y = complete(x[:, np.r_[-1, np.arange(7)]], rng.normal(size=(128, 48)), c)
    np.testing.assert_allclose(y[:, :7], x[:, :7], atol=1e-10)
    np.testing.assert_allclose(
        centered(np.column_stack((y, x[:, -1])))[1], c, atol=1e-9
    )
