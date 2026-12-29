import numpy as np

from src.nn.pop_fm.beta.imputation import Readout


def test_affine_geometry_and_shapes(tmp_path):
    r = np.random.default_rng(10)
    g = 12
    m = r.uniform(0.1, 0.3, (50, g))
    p = 2 * m
    v = 0.7 * m
    z = np.hstack(
        [m, p, v, np.broadcast_to([8.0, 65.0], (50, 2)), r.normal(size=(50, 9))]
    )
    for k in [1, 2, 3]:
        f = Readout.fit(z, g, k)
        f.save(tmp_path / "f.npz")
        f = Readout.load(tmp_path / "f.npz")
        c = f.take(z)
        assert len(f.scale) == c.shape[1] == g * k + 11
        np.testing.assert_allclose(f.expand(c), z, atol=0.001)
        np.testing.assert_allclose(
            f.geometry(c.mean(0)), f.geometry(c).mean(0), rtol=1e-7
        )
        np.testing.assert_allclose(f.expand(c[0]), f.expand(c)[0])


def test_beta_template_and_full_panel_use_the_same_marginals():
    """EXP_090 and EXP_096 use the same coordinates when outside counts are zero."""
    from src.nn.pop_fm.beta import full_panel, template

    counts = np.array([[0, 1, 3], [2, 1, 0], [4, 1, 2]], dtype=np.uint16)
    code = template.encode(full_panel.pad(counts))
    expression = np.log1p(10000 * counts.astype(float) / counts.sum(1, keepdims=True))
    expected = np.r_[expression.mean(0), (counts > 0).mean(0), (expression**2).mean(0)]
    np.testing.assert_allclose(code[:-2], expected, rtol=2e-7)
