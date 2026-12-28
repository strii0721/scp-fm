import numpy as np
import pytest

from src.nn.pop_fm.omega import Graph, LocalProjection
from src.nn.pop_fm.psi.allocation import Allocated
from src.nn.scp_fm.fit_local import Budget, fit_local
from src.nn.scp_fm.omega import OmegaFlow, training_moments
from src.nn.scp_fm.psi import AllocatedFlow


@pytest.mark.parametrize("q", [0, 1, 2, 4, 8])
def test_covariance_completions(q):
    rng = np.random.default_rng(15211)
    x = rng.normal(size=(4, 13, 18))
    s = x @ x.transpose(0, 2, 1)
    graph = Graph.learn(s, 4.0, q)
    y = graph.approximate(s)
    assert np.linalg.eigvalsh(y).min() > 0

    def observed(v):
        return graph.pack(*graph.parts(graph.rotation.T @ v @ graph.rotation))

    np.testing.assert_allclose(observed(y), observed(s), atol=1.0e-8)
    # A singular sample, then a freely moved state.
    t = x[..., :1] @ x[..., :1].transpose(0, 2, 1)
    v = graph.approximate(t)
    assert np.linalg.eigvalsh(v).min() > -1.0e-7
    np.testing.assert_allclose(observed(v), observed(t), atol=1.0e-7)
    a = rng.normal(size=(3, 13 + graph.size))
    w = graph.convert(a, True)
    assert np.linalg.eigvalsh(graph.matrix(w)).min() > -1.0e-7
    with pytest.raises(ValueError):
        graph.unpack(w)


@pytest.fixture(scope="module")
def data():
    g = 512
    rng = np.random.default_rng(15210)
    x = rng.poisson(
        np.exp(rng.normal(size=(1, g)) + rng.normal(scale=0.45, size=(768, 1)))
    )
    d = {}
    u = fit_local(
        x[:256],
        x[256:],
        np.arange(8),
        np.full(8, 64),
        np.array([f"g{i}" for i in range(g)]),
        budget=Budget(64, 128, 448, 16, 16, 7, 12, 5),
        draws=3,
        ncontrol=16,
        keep=d,
    )
    b = Allocated.build(
        u.field.codec.model.codec, "blend", np.array([64, 40, 32, 16, 12, 8, 4, 0])
    )
    m = AllocatedFlow.with_codec(u, d, b)
    return m, d, x, training_moments(m, d)


@pytest.mark.parametrize("q,r", [(0, 0), (2, 32), (8, 224)])
def test_full_roundtrip(q, r, data, tmp_path):
    base, d, x, s = data
    model = OmegaFlow.fit_from(base, d, q, r, cache=s)
    assert model.width == base.chart.j + 1 + 36 + 41 * (q + 1) + 32 + r
    z = model.encode(x[:128])
    np.testing.assert_allclose(z, model.encode(x[:128][::-1]), atol=2.0e-6)
    np.testing.assert_allclose(z, model.encode(np.tile(x[:128], (2, 1))), atol=2.0e-6)
    np.testing.assert_allclose(
        z, (model.encode(x[:64]) + model.encode(x[64:128])) / 2, atol=1.0e-5
    )
    y = model.coordinates(z)
    np.testing.assert_allclose(model.from_coordinates(y), z, atol=2.0e-5)
    assert model.expand(y).shape == (model.width + 224 - r,)
    output, z0, z1 = model.predict(x[:128], model.genes[-1])
    assert output.shape == (128, len(model.genes)) and output.dtype.kind in "iu"
    model.save(tmp_path)
    saved = OmegaFlow.load(tmp_path)
    np.testing.assert_array_equal(output, saved.decode(z1))
    c = tuple(a[0] for a in model.prepare(model.genes[-1:]))
    np.testing.assert_allclose(saved.path(z0, c)[-1], z1, atol=2.0e-6)
    with pytest.raises(ValueError):
        saved.from_coordinates(np.full_like(z, np.nan))


def test_invalid():
    with pytest.raises(ValueError):
        Graph.learn(np.zeros((1, 10, 10)), 1.0, 9)
    with pytest.raises(ValueError):
        LocalProjection.fit(np.ones((12, 223)), 16)
