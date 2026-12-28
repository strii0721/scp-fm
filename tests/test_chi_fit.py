import numpy as np
import pytest

from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.fit_local import Budget, aggregate, fit_local


def data():
    rng = np.random.default_rng(2026)
    g = 256
    x = rng.poisson(np.exp(rng.normal(size=(768, 1)) * 0.4 + rng.normal(size=(1, g))))
    genes = np.array([f"g{i}" for i in range(g)])
    idx = np.arange(8)
    for i in idx:
        x[256 + 64 * i : 256 + 64 * (i + 1), i] = 0
    budget = Budget(64, 128, 192, 16, 16, 7, 12, 5)
    return x[:256], x[256:], idx, np.full(8, 64), genes, budget


def test_local_training_and_reload(tmp_path):
    c, x, idx, s, g, b = data()
    cache = {}
    m = fit_local(
        c, x, idx, s, g, budget=b, draws=3, ncontrol=16, keep=cache, workers=2
    )
    assert not set(cache["encoder_rows"]).intersection(cache["evaluator_rows"])
    a, h = aggregate(c[:128], m.codec.basis, m.stats)
    np.testing.assert_allclose(
        a, m.codec.basis.encode(np.pad(c[:128], ((0, 0), (0, 1)))), atol=1e-5
    )
    z = m.encode(c[:128])
    np.testing.assert_allclose(z[-256:], h, atol=1e-5)
    np.testing.assert_allclose(z, m.encode(c[:128][::-1]), atol=1e-5)
    np.testing.assert_allclose(z, m.encode(np.tile(c[:128], (2, 1))), atol=1e-5)
    m.save(tmp_path)
    u = LocalFlow.load(tmp_path)
    out, z0, y = m.predict(c[:128], g[-1])
    np.testing.assert_array_equal(out, u.decode(y))
    np.testing.assert_array_equal(z0, u.coordinates(z))
    assert (
        out.shape == (128, len(g))
        and out.dtype.kind in "ui"
        and out.min() >= 0
        and out.sum(1).min() > 0
    )
    ctx = tuple(t[1] for t in u.prepare(g[-2:]))
    np.testing.assert_allclose(y, u.path(z0, ctx)[-1], atol=1e-6)
    np.testing.assert_array_equal(y, u.transport(z0, ctx))
    with pytest.raises(ValueError):
        u.predict(c[:128], "missing")
    for bad in (c[:128].astype(float), np.zeros_like(c[:128]), -c[:128], c[:127]):
        with pytest.raises(ValueError):
            u.predict(bad, g[-1])


def test_fit_rejects_bad_inputs():
    c, x, idx, s, g, b = data()
    for args in [
        (c, x, idx, s, np.repeat("x", len(g))),
        (c, -x, idx, s, g),
        (c, x, idx, s - 1, g),
        (c, x, idx * 0, s, g),
        (c, x.astype(float), idx, s, g),
    ]:
        with pytest.raises(ValueError):
            fit_local(*args, budget=b)


def test_hold_evaluation_pca_rows_fixed():
    from src.nn.scp_fm.fit_local import axes

    c, x, *_ = data()
    _, u, v = axes(c, x, 12)
    a, z, t = axes(c, x, 713, v)
    b, j, k = axes(c, x, 713, v)
    np.testing.assert_array_equal(t, v)
    np.testing.assert_array_equal(t, k)
    np.testing.assert_array_equal(z, j)
    np.testing.assert_array_equal(a.axes, b.axes)
    assert not np.intersect1d(z, t).size and not np.array_equal(z, u)
    for bad in [v[:-1], v.astype(float), v * 0, v + 1000, -v]:
        with pytest.raises(ValueError):
            axes(c, x, 714, bad)
