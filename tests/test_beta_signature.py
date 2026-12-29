import numpy as np

from src.nn.pop_fm.beta.signature import Signature


def test_kernel_averaging():
    rng = np.random.default_rng(71)
    signature = Signature(611)
    x = rng.normal(size=(70, 611))
    design = signature.cells(x)
    z = signature.encode(x)
    assert z.shape == (2304,)
    np.testing.assert_allclose(design.mean(0), z, atol=1e-11)
    np.testing.assert_allclose(signature.encode(x[::-1]), z, atol=1e-11)
    np.testing.assert_allclose(
        (signature.encode(x[:35]) + signature.encode(x[35:])) / 2, z, atol=1e-11
    )
    use = signature.select(design, z, 17)
    assert len(use) == len(set(use)) == 17
    np.testing.assert_array_equal(use, signature.select(design, z, 17))


def test_shapes_same_covariance():
    p = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    q = np.array([[-np.sqrt(2.0)], [0.0], [0.0], [np.sqrt(2.0)]])
    x = np.repeat(2.0 + p, 80, axis=1)
    y = np.repeat(2.0 + q, 80, axis=1)
    s = Signature(80)
    np.testing.assert_allclose(x.T @ x, y.T @ y)
    assert np.linalg.norm(s.encode(x) - s.encode(y)) > 0.1
