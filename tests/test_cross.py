import numpy as np
from test_beta_projection import fixture

from src.nn.pop_fm.beta.completion import covariance
from src.nn.pop_fm.beta.sparse.covariance import Cross, tr


def test_observed_moments_round_trip(tmp_path):
    _, ref, z = fixture()
    u = ref.take(z).astype(float)
    j = ref.depth_index
    ld = ref.basis.log_depth
    C = covariance(u, u[..., j - 4 : j], j, ld)
    for k in range(5):
        for style in ("ordered", "learned"):
            a = Cross.fit(k, style, C, C, ld)
            a.save(tmp_path / "moments.npz")
            a = Cross.load(tmp_path / "moments.npz")
            v = a.take(u)
            np.testing.assert_allclose(a.take(u.mean(0)), v.mean(0), atol=1e-8)
            y = a.convert(v)
            np.testing.assert_allclose(a.convert(y, True), v, atol=1e-8)
            np.testing.assert_allclose(a.take(a.expand(v)), v, atol=1e-8)
            np.testing.assert_allclose(a.matrix(v), a.approximate(C), atol=1e-8)
            assert np.linalg.eigvalsh(a.matrix(v)).min() > 0
            Q = tr(a.rotation) @ (a.matrix(v) - C) @ a.rotation
            np.testing.assert_allclose(Q[..., :, : k + 1], 0, atol=1e-8)
            np.testing.assert_allclose(np.diagonal(Q, axis1=-1, axis2=-2), 0, atol=1e-8)
            if k == 4:
                np.testing.assert_allclose(a.expand(v), u, atol=1e-8)
            p = y[0]
            q = y[-1]
            for r in np.linspace(-0.1, 1.1, 11):
                t = a.convert((1 - r) * p + r * q, True)
                assert np.linalg.eigvalsh(a.matrix(t)).min() > -1e-8
