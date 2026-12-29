"""Interface and numerical tests for EXP_087."""

import numpy as np
import pytest

from src.nn.pop_fm.gamma.geometry import GeometricMoments


def test_087_flat_and_compact():
    model = GeometricMoments()
    rng = np.random.default_rng(9)
    x = rng.uniform(0.05, 2, (128, 6836)).astype("f")
    x[rng.random(x.shape) < 0.75] = 0
    code = model.encode(x)
    y = model.flat(code)
    assert y.shape == (model.size,) and y.dtype == np.float32
    assert model.nbytes(code) < x.nbytes < y.nbytes
    np.testing.assert_allclose(model.flat(model.unpack(y)), y, rtol=1e-6)
    np.testing.assert_allclose(model.flat(model.encode(x[::-1])), y, atol=1e-6)
    z, p, info = model.recover(model.unpack(y))
    assert info["rank"] == 128
    np.testing.assert_allclose(p, 1 / 128, atol=1e-6)
    i = (z @ x.T).argmax(axis=1)
    assert len(np.unique(i)) == 128
    assert np.linalg.norm(z - x[i]) / np.linalg.norm(x) < 0.002
    # Appending geometric fields leaves recovered support and random draws unchanged.
    original = model.codec.sample(code[0], 128, np.random.default_rng(42))
    np.testing.assert_array_equal(
        model.sample(code, 128, np.random.default_rng(42)), original
    )
    print(
        "fields, packed bytes, flat bytes, input bytes",
        model.size,
        model.nbytes(code),
        y.nbytes,
        x.nbytes,
    )


def test_bad_input():
    m = GeometricMoments(5)
    with pytest.raises(ValueError):
        m.encode(np.empty((2, 4)))
    with pytest.raises(ValueError):
        m.unpack(np.ones(m.size - 1))
    with pytest.raises(ValueError):
        m.unpack(np.full(m.size, np.nan))
    with pytest.raises(ValueError):
        GeometricMoments(5, {"missing": 3})


def test_summed_metric():
    x = np.random.default_rng(17).random((2, 32, 120)).astype("f")
    m = GeometricMoments(120)
    a, b = map(m.encode, x)
    expected = (m.auxiliary * np.linalg.norm(a[0].flat() - b[0].flat())) ** 2
    expected += sum(
        (v * np.linalg.norm(a[1][k] - b[1][k])) ** 2 for k, v in m.weights.items()
    )
    np.testing.assert_allclose(
        np.linalg.norm(m.flat(a) - m.flat(b)) ** 2, expected, rtol=1e-5
    )


def test_gamma_added_fields_do_not_change_the_recovered_samples():
    from src.nn.pop_fm import gamma

    cells = np.random.default_rng(6).uniform(0, 1, size=(9, 7)).astype("f")
    base = gamma.MultiTagMoments(7)
    extended = gamma.GeometricMoments(7)
    support, fields = extended.encode(cells)
    expected = base.sample(base.encode(cells), 12, np.random.default_rng(10))
    changed = {key: np.zeros_like(value) for key, value in fields.items()}
    assert any(np.any(value) for value in fields.values())
    actual = extended.sample((support, changed), 12, np.random.default_rng(10))
    np.testing.assert_array_equal(actual, expected)
