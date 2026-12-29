import numpy as np

from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.imputation import Readout
from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.pop_fm.beta.projection import BlockCodec
from src.nn.scp_fm.log_chart import (
    LogChart,
    aligned_lift,
    install,
    matrix_function,
    unpack,
)
from src.nn.scp_fm.population import Chart


def test_log_spd_chart():
    rng = np.random.default_rng(113)
    g = 192
    b = Basis(np.ones(g), np.linalg.qr(rng.normal(size=(g, 5)))[0], 6)
    cells = rng.poisson(2, size=(26, 40, g))
    a = np.stack([b.encode(pad(v)) for v in cells])
    ref = PopulationCodec(
        b,
        Readout.fit(a, g, 1),
        np.arange(g),
        np.zeros(7),
        np.ones(7),
        a[:, :g].mean(0),
        np.zeros((7, g)),
    )
    c = BlockCodec.fit(ref, a[0], a, 32, 4, 128, 64, True)
    x = c.take(a)
    m = LogChart(c)
    z = m.convert(x)
    np.testing.assert_allclose(m.convert(z, True), x, atol=1e-6)
    j = c.depth_index
    for u in [z[0], (z[1] + z[2]) / 2, z[4] + rng.normal(size=len(z[4])) * 0.1]:
        y = m.convert(u, True)
        S = matrix_function(unpack(u, j, 6, b.log_depth), True)
        np.testing.assert_allclose(
            Chart(c).convert(y), install(u, S, j, b.log_depth), atol=1e-7
        )
        _, cov = b.moments(aligned_lift(c, y))
        assert np.linalg.eigvalsh(cov).min() > 0
        np.testing.assert_allclose(cov, S, atol=1e-7)
    i = int(c.order[17])
    v = m.directions([i])[0]
    shifted = c.restore_mean(m.convert(z[0] + 0.17 * v, True), False, False)
    np.testing.assert_allclose(shifted[i], a[0, i] + 0.17, atol=2e-6)


def test_constant_block():
    D = matrix_function(np.zeros((5, 5)))
    np.testing.assert_allclose(matrix_function(D, True), np.eye(5) * 1e-7, atol=1e-10)
