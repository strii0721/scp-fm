import numpy as np
import pytest

from src.nn.pop_fm.lambda_pop import Basis
from src.nn.pop_fm.mu import pad
from src.nn.pop_fm.nu import Readout
from src.nn.pop_fm.nu.state import PopulationCodec
from src.nn.pop_fm.pi import BlockCodec, directions, inverse


def test_all_rotations():
    rng = np.random.default_rng(1)
    for r in (8, 16, 24, 32, 40, 48, 64):
        op = directions(r, 10702)
        np.testing.assert_allclose(op @ op.T, np.eye(r), atol=1e-8)
        z = rng.normal(size=(5, 12, r)) * 4
        for mode in [True, False]:
            np.testing.assert_allclose(inverse(z, op, mode) @ op.T, z, atol=1e-7)
        if r >= 16:
            spike = 20 * np.eye(64)
            np.testing.assert_allclose(inverse(spike @ op.T, op), spike, atol=1e-8)


def fixture():
    rng = np.random.default_rng(19)
    g = 170
    b = Basis(rng.random(g), np.linalg.qr(rng.normal(size=(g, 4)))[0], 6)
    a = rng.poisson(2, size=(24, 32, g))
    z = np.stack([b.encode(pad(x)) for x in a])
    ref = PopulationCodec(
        b,
        Readout.fit(z, g, 1),
        np.arange(g),
        np.zeros(6),
        np.ones(6),
        z[:, :g].mean(0),
        rng.normal(size=(6, g)) * 0.001,
    )
    return a, ref, z


def test_serialization_and_population_properties(tmp_path):
    a, ref, z = fixture()
    for rank in [16, 32, 64]:
        b = BlockCodec.fit(ref, z[0], z, rank, rank, 128)
        b.save(tmp_path / "obs.npz")
        m = BlockCodec.load(tmp_path / "obs.npz", ref)
        x = a[0]
        t = m.encode(x)
        assert len(t) == m.width
        np.testing.assert_allclose(m.take(z)[0], t, atol=2e-5)
        np.testing.assert_allclose(m.encode(x[::-1]), t, atol=2e-6)
        np.testing.assert_allclose(m.encode(np.vstack([x, x])), t, atol=2e-6)
        np.testing.assert_allclose(
            (m.encode(x[:7]) * 7 + m.encode(x[7:]) * 25) / 32, t, atol=1e-5
        )
        assert (m.decode(t, a[1]) >= 0).all()
        if rank == 64:
            np.testing.assert_allclose(m.restore_mean(m.take(z)), z[:, :170], atol=1e-6)
        with pytest.raises(ValueError):
            m.encode(a[0, :, :-1])
