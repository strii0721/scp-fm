from dataclasses import replace

import numpy as np
import pytest
from test_beta_projection import fixture

from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.sparse import SparseCodec, frame, posterior
from src.nn.scp_fm.population import Chart


def test_restricted_correction():
    r = np.random.default_rng(12101)
    for rank in [0, 8, 16, 24, 32]:
        A = frame(rank, 12101, 128)
        x = r.normal(size=(8, 20, 128))
        x[..., 0] -= 40
        z = x @ A.T
        expected = np.full_like(x, 45.0)
        e = posterior(z, A, expected)
        np.testing.assert_allclose(e @ A.T, z, atol=1e-8)
        if rank >= 16:
            assert np.mean(abs(e[..., 0] - x[..., 0])) < 4
    with pytest.raises(ValueError):
        posterior(z, A, expected, rate=1)


def test_groups(tmp_path):
    a, ref, z = fixture()
    g = len(ref.avg)
    old = BlockCodec.fit(ref, z[0], z, 16, 4, 128, 64, True)
    for exact in (0, 64):
        for low in (0, 4):
            m = SparseCodec.make(old, z[0, :g], exact, 12, low, n=64)
            m.save(tmp_path / "u.npz")
            m = SparseCodec.load(tmp_path / "u.npz", ref)
            x = m.encode(a[1])
            assert x.shape == (m.width,)
            np.testing.assert_allclose(m.encode(a[1][::-1]), x, atol=2e-5)
            np.testing.assert_allclose(m.encode(np.vstack([a[1], a[1]])), x, atol=2e-5)
            np.testing.assert_allclose(
                m.encode(a[1][:16]) / 2 + m.encode(a[1][16:]) / 2, x, atol=3e-5
            )
            d = np.zeros((3, g))
            ix = np.array([2, 71, 130])
            d[np.arange(3), ix] = 1
            np.testing.assert_allclose(
                m.combine(z[2, :g] + d, z[2, 3 * g :] + np.zeros((3, 1)))
                - m.take(z[2]),
                Chart(m).directions(ix),
                atol=4e-5,
            )
            for code in [x, m.take(z), m.take(z).reshape(3, 8, -1)]:
                for strategy in ("linear", "peak", "posterior"):
                    b = replace(m, strategy=strategy)
                    u = b.restore_mean(code, clip=False)
                    np.testing.assert_allclose(
                        u,
                        b.residual(code)
                        + b.predict(code[..., b.n_mean : b.depth_index], None),
                    )
                    assert np.isfinite(u).all()
                    np.testing.assert_allclose(
                        u[..., b.order[:exact]],
                        np.asarray(b.restore_mean(code, False, False))[
                            ..., b.order[:exact]
                        ],
                        atol=1e-5,
                    )
