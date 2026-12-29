import numpy as np

from src.nn.pop_fm.beta.cross_moments.flow import Chart, PopulationFlow, centered_flow


def test_preserves_shared_axis_and_affine_mixtures(tmp_path):
    rng = np.random.default_rng(9)
    control = rng.normal(size=28).astype("f")
    control[15] = 8.3
    avg = control + rng.normal(size=28) * 0.2
    x = avg + rng.normal(size=(80, 28)) * 0.5
    y = x[:, None] + rng.normal(size=(80, 6, 28)) * 0.08
    chart = Chart.fit(control, avg, x, y, rng.integers(130, 480, 80), 5, 16)
    np.testing.assert_allclose(chart.restore(chart.encode(avg)), avg, atol=3e-6)
    np.testing.assert_allclose(
        chart.encode(0.3 * x[1] + 0.7 * x[0]),
        0.3 * chart.encode(x[1]) + 0.7 * chart.encode(x[0]),
        atol=1e-6,
    )
    z = chart.encode(x)
    np.testing.assert_allclose(chart.encode(chart.restore(z)), z, atol=5e-6)
    chart = chart.truncate(8)
    vals = chart.encode(avg)
    net = PopulationFlow(
        chart,
        vals,
        rng.normal(size=(10, 5)),
        rng.normal(size=(10, 8)),
        "poly",
        np.ones(3) * 0.3,
        np.eye(8),
    )
    net.save(tmp_path / "model.npz")
    f = PopulationFlow.load(tmp_path / "model.npz")
    cond = rng.normal(size=5)
    np.testing.assert_allclose(f.move(vals, cond), net.move(vals, cond, "translation"))
    np.testing.assert_allclose(f.move(vals, None, "mean"), vals)
    target = 2 + 5 * np.arange(3)
    np.testing.assert_allclose(
        f.readout(vals, 2)[target], control[target] * 0.3, rtol=1e-6
    )


def test_linear_flow_matches_covariance():
    rng = np.random.default_rng(731)
    a, b = rng.normal(size=(2, 32, 8))
    c0 = a.T @ a
    c1 = b.T @ b
    coupling = centered_flow(c0, c1, 32)
    assert np.linalg.norm(coupling.T @ c0 @ coupling - c1) / np.linalg.norm(c1) < 1e-4
