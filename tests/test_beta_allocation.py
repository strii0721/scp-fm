import numpy as np
import pytest

from src.nn.pop_fm.beta.allocation import Constrained
from src.nn.scp_fm.fit_local import Budget, fit_local
from src.nn.scp_fm.psi import CompactFlow


@pytest.fixture(scope="module")
def parent():
    rng = np.random.default_rng(80011)
    g = 512
    x = rng.poisson(np.exp(rng.normal(size=(768, 1)) * 0.4 + rng.normal(size=(1, g))))
    genes = np.array([f"g{i}" for i in range(g)])
    idx = np.arange(8)
    cache = {}
    m = fit_local(
        x[:256],
        x[256:],
        idx,
        np.full(8, 64),
        genes,
        budget=Budget(64, 128, 448, 16, 16, 7, 12, 5),
        draws=3,
        ncontrol=16,
        keep=cache,
    )
    return m, cache, x


@pytest.mark.parametrize("inverse", ["linear", "posterior", "multi"])
def test_measurement_nullspace(parent, inverse):
    m, a, x = parent
    b = Constrained.make(
        m.field.codec.model.codec, (64, 192, 448, 16, 8), "blend", inverse
    )
    w = a["full"][:3, :2]
    z = b.take(w)
    r = b.restore_mean(z, clip=False)
    np.testing.assert_allclose((r - b.base_value(z)) @ b.directions, 0, atol=1e-7)
    np.testing.assert_allclose(b.combine(r, w[..., 3 * len(m.genes) :]), z, atol=3e-5)
    np.testing.assert_allclose(z[0, 0], b.encode(x[256:320]), atol=3e-5)
    assert z.shape[-1] == b.width
    np.testing.assert_allclose(b.restore_mean(z[2, 0], clip=False), r[2, 0], atol=1e-6)


def test_load_and_integrate(parent, tmp_path):
    m, a, x = parent
    s = CompactFlow.refit(m, a, (64, 128, 448, 12, 4), "noise", "posterior", True)
    y, z, v = s.predict(x[:128], m.genes[-1])
    s.save(tmp_path)
    with np.load(tmp_path / "block.npz") as u:
        assert "correction" not in u.files
    model = CompactFlow.load(tmp_path)
    assert model.width < m.width
    np.testing.assert_array_equal(model.decode(v), y)
    np.testing.assert_array_equal(model.coordinates(model.encode(x[:128])), z)
    pair = [t[0] for t in model.prepare(m.genes[-1:])]
    np.testing.assert_allclose(model.path(z, pair)[-1], v, atol=1e-6)


def test_budget_and_roundtrip(parent, tmp_path):
    from itertools import product

    from src.nn.pop_fm.beta.allocation.allocation import Allocated, allocation, loss_table, optimum
    from src.nn.scp_fm.psi import AllocatedFlow

    rng = np.random.default_rng(13822)
    d = rng.uniform(size=(6, 3))
    ranks = np.array([0, 4, 8])
    w = optimum(d, 20, ranks)
    target = min(
        sum(d[i, j] for i, j in enumerate(s))
        for s in product(range(3), repeat=6)
        if sum(s) == 5
    )
    assert np.isclose(d[np.arange(6), w // 4].sum(), target)
    m, a, x = parent
    b = m.field.codec.model.codec
    table = loss_table(b, a["controls"], "blend", rows=192)
    assert table.shape == (8, 13, 5)
    ix = allocation(table, 172, 0.5)
    assert ix.sum() == 172
    q = Allocated.build(b, "blend", ix)
    assert q.n_mean == 172 + 7
    z = q.encode(x[:128])
    y = q.restore_mean(z, clip=False)
    np.testing.assert_allclose(q.combine(y, z[q.depth_index :]), z, atol=2e-5)
    model = AllocatedFlow.with_codec(m, a, q)
    result, z0, z1 = model.predict(x[:128], m.genes[-1])
    model.save(tmp_path)
    u = AllocatedFlow.load(tmp_path)
    np.testing.assert_array_equal(u.decode(z1), result)
    np.testing.assert_array_equal(u.coordinates(u.encode(x[:128])), z0)


def test_two_shifts_against_full_gaussian_enumeration():
    from itertools import combinations, product

    from src.nn.pop_fm.beta.allocation.pairs import recover_pairs, support
    from src.nn.pop_fm.beta.sparse import frame, posterior

    rng = np.random.default_rng(13803)
    w = frame(4, 14002, 8)
    gram = w.T @ w
    z = rng.normal(size=(4, 4)) * 3
    base = rng.uniform(2, 18, size=(4, 8))
    x = z @ w
    mean = support(x, gram, base, pairs=False)
    np.testing.assert_allclose(
        x + mean - mean @ gram, posterior(z, w, base), atol=1e-10
    )
    expected = support(x, gram, base)
    prior = np.array([1 / 12000, 1 / 4000])
    for i in range(len(z)):
        total = 0
        estimate = 0
        for k in [0, 1, 2]:
            for S in combinations(range(8), k):
                for types in product([0, 1], repeat=k):
                    mu = np.zeros(8)
                    sigma = np.zeros(8)
                    prob = 1.0
                    for j, t in zip(S, types, strict=True):
                        mu[j] = -0.9 * base[i, j] if t == 0 else 0
                        sigma[j] = 1 + (0.14 * base[i, j]) ** 2 if t == 0 else 36
                        prob *= prior[t] / (1 - 8 * sum(prior))
                    a = np.eye(4) + (w * sigma) @ w.T
                    d = z[i] - w @ mu
                    v = np.linalg.solve(a, d)
                    val = mu + sigma * (w.T @ v)
                    scale = prob * np.exp(-0.5 * d @ v) / np.sqrt(np.linalg.det(a))
                    total += scale
                    estimate += scale * val
        np.testing.assert_allclose(estimate / total, expected[i], atol=1e-10)
    np.testing.assert_allclose(recover_pairs(z, w, base, 0) @ w.T, z, atol=1e-10)


def test_isotropic_frame(parent, tmp_path):
    from dataclasses import replace

    from src.nn.pop_fm.beta.compact.frames import Framed, coherence, smooth_frame
    from src.nn.pop_fm.beta.allocation.allocation import Allocated
    from src.nn.pop_fm.beta.sparse import frame

    m, a, x = parent
    b = m.field.codec.model.codec
    c = Framed.convert(
        replace(
            Allocated.build(b, "blend", [64, 32, 24, 20, 8, 4, 4, 0]), strategy="pair"
        )
    )
    z = c.encode(x[:128])
    np.testing.assert_allclose(
        (c.encode(x[:32]) + 3 * c.encode(x[32:128])) / 4, z, atol=2e-5
    )
    for rank in [4, 8, 20, 32, 44, 64]:
        w = smooth_frame(rank)
        assert coherence(w).max() <= coherence(frame(rank, 14002, 64)).max() + 1e-10
        np.testing.assert_allclose(w @ w.T, np.eye(rank), atol=1e-9)
        np.testing.assert_allclose(np.square(w).sum(0), rank / 64, atol=1e-9)
    c.save(tmp_path / "test.npz")
    other = Framed.load(tmp_path / "test.npz", b.ref)
    np.testing.assert_array_equal(other.encode(x[:128]), z)
    np.testing.assert_allclose(
        other.restore_mean(z, clip=False), c.restore_mean(z, clip=False)
    )
    np.testing.assert_allclose(
        c.project(
            c.restore_mean(z, clip=False) - c.predict(z[c.n_mean : c.depth_index], None)
        ),
        z[: c.n_mean],
        atol=1e-5,
    )
