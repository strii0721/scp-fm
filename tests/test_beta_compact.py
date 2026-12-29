import numpy as np
import pytest

from src.nn.pop_fm.beta.compact import Graph, LocalProjection
from src.nn.pop_fm.beta.allocation.allocation import Allocated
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


@pytest.mark.parametrize("kind", ["raw", "affine"])
def test_fully_additive_coordinates(kind, data, tmp_path):
    from src.nn.scp_fm.additive import AdditiveFlow, completed
    from src.nn.scp_fm.composition import ProfileFlow, profile_bank

    base, d, x, s = data
    m = OmegaFlow.fit_from(base, d, 8, 32, cache=s)
    bank = profile_bank(
        m.field.codec.model.codec.basis, x[:256], x[256:], np.full(8, 64), d
    )
    parent = ProfileFlow.fit_from(m, d, bank)
    source = parent.encode(x[:128])
    np.testing.assert_allclose(
        parent.from_coordinates(parent.coordinates(source)), source, atol=2.0e-5
    )
    parent.save(tmp_path / "prev")
    saved = ProfileFlow.load(tmp_path / "prev")
    np.testing.assert_array_equal(
        saved.predict(x[:128], saved.genes[-1])[0],
        parent.predict(x[:128], saved.genes[-1])[0],
    )
    model = AdditiveFlow.fit_from(parent, d, dict(controls=bank[1], full=bank[2]), kind)
    np.testing.assert_array_equal(source, model.encode(x[:128]))
    z = np.stack([model.encode(v) for v in [x[:29], x[29:128], x[128:256]]])
    u = model.coordinates(z)
    np.testing.assert_allclose(model.from_coordinates(u), z, atol=2.0e-5)
    mixture = np.array([0.3, 0.2, 0.5])
    np.testing.assert_allclose(model.coordinates(mixture @ z), mixture @ u, atol=1.0e-6)
    np.testing.assert_allclose(
        model.coordinates(source), np.array([29, 99]) @ u[:2] / 128, atol=1.0e-4
    )
    y, a, b = model.predict(x[:128], model.genes[-1])
    assert y.dtype.kind in "iu" and y.min() >= 0 and y.sum(1).min() > 0
    model.save(tmp_path / "next")
    net = AdditiveFlow.load(tmp_path / "next")
    np.testing.assert_array_equal(y, net.decode(b))
    np.testing.assert_array_equal(u, net.coordinates(z))
    noisy = net.from_coordinates(u + np.random.default_rng(0).normal(size=u.shape))
    corrected = net.chart.project(noisy)
    assert completed(corrected[:, -128:]).min() > -1.0e-7
    assert net.chart.repair_costs(noisy).max() > 1.0e-3
    assert net.chart.repair_costs(corrected).max() < 1.0e-6


def test_full_spectral_path(data, tmp_path):
    from src.nn.scp_fm.composition import ProfileFlow, profile_bank
    from src.nn.scp_fm.spectral import SpectralFlow, prefix, spectral_bank

    base, d, x, s = data
    m = OmegaFlow.fit_from(base, d, 8, 32, cache=s)
    args = (m.codec.basis, x[:256], x[256:], np.full(8, 64), d)
    bank = profile_bank(*args)
    primary = ProfileFlow.fit_from(m, d, bank)
    h = spectral_bank(*args, width=128)
    model = SpectralFlow.fit_from(
        primary, d, dict(controls=bank[1], full=bank[2]), prefix(h, 64)
    )
    assert model.width == primary.width + 64
    z = model.encode(x[:128])
    np.testing.assert_array_equal(z[:-64], primary.encode(x[:128]))
    np.testing.assert_allclose(
        z, (model.encode(x[:64]) + model.encode(x[64:128])) / 2, atol=1e-5
    )
    u = model.coordinates(z)
    np.testing.assert_allclose(model.from_coordinates(u), z, atol=1.0e-5)
    np.testing.assert_allclose(model.spectral_at(u), z[-64:], atol=1e-6)
    np.testing.assert_array_equal(
        model.decode(u, spectral=0.0),
        primary.decode(primary.coordinates(z[:-64]), strength=0.1),
    )
    model.save(tmp_path)
    alt = SpectralFlow.load(tmp_path)
    y, z0, z1 = model.predict(x[:128], model.genes[-1])
    np.testing.assert_array_equal(y, alt.decode(z1))
    np.testing.assert_array_equal(z0, alt.coordinates(alt.encode(x[:128])))
    ctx = tuple(a[0] for a in alt.prepare(model.genes[-1:]))
    path = alt.path(z0, ctx)
    np.testing.assert_allclose(path[-1], z1, atol=1e-5)
    assert (
        np.linalg.norm(z1[-64:] - z0[-64:]) > 0
        and y.dtype.kind in "iu"
        and y.min() >= 0
    )
    with pytest.raises(ValueError):
        model.decode(np.full_like(z1, np.nan))
