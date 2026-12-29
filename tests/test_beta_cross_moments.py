import numpy as np
import pytest

from src.nn.pop_fm.beta.template import Template, expression
from src.nn.pop_fm.beta.cross_moments import Basis, recolor


def fixture():
    rng = np.random.default_rng(42)
    x = rng.poisson(2.2, (128, 231)).astype(np.uint16)
    x[:, -1] = rng.integers(200, 600, len(x))
    a = np.linalg.qr(rng.normal(size=(230, 14)))[0].astype("f")
    b = Basis(expression(x).mean(0), a, 6.7)
    return x, b, rng


def test_additive_and_projection():
    x, b, rng = fixture()
    z = b.encode(x)
    assert len(z) == b.size
    for s in [x[::-1], np.repeat(x, 2, axis=0)]:
        np.testing.assert_allclose(z, b.encode(s), atol=1e-6)
    np.testing.assert_allclose(
        z, 0.25 * b.encode(x[:32]) + 0.75 * b.encode(x[32:]), atol=5e-6
    )
    q, c = b.moments(z)
    t = b.projected(x)
    ld = np.log(x.sum(1))
    np.testing.assert_allclose(t.mean(0), q, atol=2e-6)
    np.testing.assert_allclose(np.cov(np.c_[t, ld].T, bias=True), c, atol=1e-5)
    y = recolor(t, rng.normal(size=len(t)), c)
    np.testing.assert_allclose(y.T @ y / len(y), c[:-1, :-1], atol=1e-6)
    with pytest.raises(ValueError):
        b.moments(z[:-1])


def test_decoder_constraints_and_progress():
    x, b, rng = fixture()
    z = b.encode(x)
    init = Template(x[::-1], 17).decode(z[: b.width])
    rng.permuted(init[:, :-1], axis=0, out=init[:, :-1])
    dec, errors = b.refine(init, z, return_path=True)
    assert np.all(dec >= 0) and dec.dtype.kind == "i" and errors[-1] < errors[0]
    assert np.all(np.diff(errors) <= 0)
    np.testing.assert_array_equal(np.sort(dec[:, :-1], 0), np.sort(init[:, :-1], 0))
    np.testing.assert_array_equal(dec.sum(1), init.sum(1))
    np.testing.assert_array_equal(b.refine(init, z), dec)
    np.testing.assert_array_equal(b.refine(init, z, sweeps=0), init)


def test_same_marginals():
    x, b, rng = fixture()
    x[:, -1] = 1500 - x[:, :-1].sum(1, dtype=int)
    y = x.copy()
    y[:, :-1] = rng.permuted(x[:, :-1], axis=0)
    y[:, -1] = 1500 - y[:, :-1].sum(1, dtype=int)
    a = b.encode(x)
    d = b.encode(y)
    np.testing.assert_allclose(a[: b.width], d[: b.width], atol=1e-6)
    assert np.linalg.norm(a[b.width :] - d[b.width :]) > 0.01
    assert np.isfinite(b.decode(a, y)).all()
