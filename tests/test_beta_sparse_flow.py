import numpy as np
from test_beta_projection import fixture

from src.nn.pop_fm.beta.cross_moments.flow import centered_flow
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.pop_fm.beta.completion import covariance
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive, response_axes
from src.nn.pop_fm.beta.sparse.covariance import Cross
from src.nn.scp_fm.tau import logratio
from src.nn.scp_fm.upsilon import ShortChart, hist_inverse, integrate


def test_coordinates_and_path():
    rng = np.random.default_rng(123)
    p = (
        rng.multinomial(128, np.ones(33) / 33, size=(20, 8))[..., :-1].reshape(20, -1)
        / 128
    )
    np.testing.assert_allclose(hist_inverse(logratio(p)), p, atol=1e-8)
    A, B = [np.cov(rng.normal(size=(5, 12))) for _ in range(2)]
    it = integrate(A, B)
    np.testing.assert_allclose(it[0], np.eye(5))
    np.testing.assert_allclose(it[-1], centered_flow(A, B))
    assert np.linalg.norm(it[-1].T @ A @ it[-1] - B) / np.linalg.norm(B) < 0.001


def test_direct_shift_only_affects_mean():
    _, ref, z = fixture()
    g = len(ref.avg)
    b = BlockCodec.fit(ref, z[0], z, 16, 4, 128, 64, True)
    base = z[0, :g]
    ax = response_axes(b, base, z[:, :g], np.arange(len(z)), 4)
    m = Adaptive.make(b, base, ax, 0, 16, 24, 128, 64)
    t = m.take(z).astype(float)
    j = m.depth_index
    C = covariance(t, t[..., m.n_mean : j], j, m.basis.log_depth)
    cross = Cross.fit(2, "ordered", C, C, m.basis.log_depth)
    chart = ShortChart(m, cross)
    a = chart.take(z)
    ix = np.arange(len(z))
    v = a + chart.directions(ix) * 0.5
    new = chart.convert(v, True)
    np.testing.assert_allclose(
        cross.matrix(new), cross.matrix(cross.take(t)), atol=1e-7
    )
    np.testing.assert_allclose(chart.convert(new), v, atol=1e-7)
