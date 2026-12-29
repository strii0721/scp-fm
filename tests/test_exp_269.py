import numpy as np
import pytest
import torch

from src.data.pop_fm.observed import log_cp10k
from src.nn.pop_fm.alpha.neural_population import (
    MAX_EXPRESSION,
    CellNetwork,
    NeuralPopulation,
)


@pytest.fixture
def sample():
    torch.manual_seed(5)
    rng = np.random.default_rng(0)
    c = rng.integers(0, 6, (8, 16))
    n = CellNetwork(16, 32, 4)
    n.fit_location(torch.from_numpy(log_cp10k(c)))
    return NeuralPopulation(
        n, rng.normal(size=(8, 4)), 0.3, [str(i) for i in range(16)]
    ), c


@pytest.mark.parametrize("how", ["balanced", "nearest", "soft"])
def test_code_only(sample, how, tmp_path):
    m, c = sample
    z = m.encode_counts(c, m.genes, how)
    assert z.shape == (8, 5) and z.dtype == np.float32
    np.testing.assert_allclose(z[:, 0].sum(), 1.0, atol=1e-7)
    for y in [c[::-1], np.tile(c, (2, 1))]:
        np.testing.assert_allclose(m.encode_counts(y, m.genes, how), z, atol=1e-7)
    q = m.generate(z, 27, 42)
    assert q.min() >= 0 and q.max() <= MAX_EXPRESSION + 1e-6
    assert q.shape == (27, 16) and not np.array_equal(q, m.generate(z, 27, 21))
    m.save(tmp_path / "a.pt")
    np.testing.assert_array_equal(
        q, NeuralPopulation.load(tmp_path / "a.pt").generate(z, 27, 42)
    )


def test_balanced_preserves_all_compressed_rows(sample):
    m, c = sample
    x = log_cp10k(c)
    v = m.cells(x)
    p, u = m.unpack(m.encode(x, "balanced"))
    np.testing.assert_allclose(
        np.sort(v, axis=0), np.sort(u.numpy(), axis=0), atol=1e-6
    )
    np.testing.assert_allclose(p, 1 / len(x))
    for scale in [2, 4, 8]:
        np.testing.assert_allclose(m.encode(x[:scale])[:, 0], 1 / 8)
    with pytest.raises(ValueError):
        m.encode_counts(c, m.genes[::-1])
    with pytest.raises(ValueError):
        m.encode_counts(c.astype(float), m.genes)
    with pytest.raises(ValueError):
        m.generate(np.zeros((8, 5)), 2, 5)


def test_training_and_random_control(sample):
    _, c = sample
    x = torch.from_numpy(log_cp10k(c))
    for frozen in (False, True):
        net = CellNetwork(16, 32, 4, frozen)
        net.fit_location(x)
        loss = net.loss(x)
        assert torch.isfinite(loss)
        loss.backward()
        assert all((p.grad is None) == frozen for p in net.encoder.parameters())
        assert all(torch.isfinite(p.grad).all() for p in net.decoder.parameters())
