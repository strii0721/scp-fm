import numpy as np
import pytest

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.epsilon.spectral_reconstruction import summarize


def test_equal_line_weighting_and_completeness():
    parts = [
        [
            dict(
                target=str(i),
                arm="iid",
                round=r,
                seed=17,
                **dict.fromkeys(METRICS, float(n)),
            )
            for i in range(n)
            for r in range(2)
        ]
        for n in [2, 4, 9]
    ]
    out = summarize(parts, ["iid"], [17], 2, [2, 4, 9])
    np.testing.assert_allclose(out["iid"], 5.0)
    parts[0].append(parts[0][0])
    with pytest.raises(ValueError):
        summarize(parts, ["iid"], [17], 2, [2, 4, 9])


import torch

from src.nn.pop_fm.epsilon.spectral_population import SpectralPopulation, packed_size
from src.nn.pop_fm.shared.interval_code import Marginal


def model():
    r = np.random.default_rng(17)
    q, _ = np.linalg.qr(r.normal(size=(12, 9)))
    pc = {"loadings": q, "variance": np.arange(1, 10), "location": np.arange(12) * 0.2}
    marginal = Marginal(torch.ones(12, 1), torch.ones(12, 1, 4))
    return SpectralPopulation(marginal, pc, 5, 9, "cpu"), torch.tensor(
        r.random((5, 12)), dtype=torch.float32
    )


def test_symmetric_moments_reconstruct_projected_rows():
    m, x = model()
    code = m.encode(x)
    assert code.bytes_used() == 4 * packed_size(12, 1, 5, 9)
    z = m.recover(code)
    u = (x - m.loc) @ m.v
    torch.testing.assert_close(u[u[:, 0].argsort()], z.scores, rtol=2e-5, atol=1e-5)
    np.testing.assert_allclose(z.probabilities, 1 / len(x), atol=1e-10)
    for a, b, c in zip(code, m.encode(x[:2]), m.encode(x[2:]), strict=True):
        torch.testing.assert_close(a, (2 * b + 3 * c) / len(x), atol=1e-6, rtol=1e-6)


def test_correction_and_nonunique_input():
    m, x = model()
    x[0] = x[1]
    code = m.encode(x)
    z = m.recover(code)
    assert len(z.scores) == len(x) - 1
    y = m.generate(z, 11, np.random.default_rng(42))
    c = y["corrected"]
    assert c.shape == (11, 12) and torch.all(c >= 0)
    torch.testing.assert_close(c.sort(0).values, y["initial"].sort(0).values)
    torch.testing.assert_close(c, m.decode(code, 11, 42))
    with pytest.raises(ValueError):
        m.decode(code, 0, 42)
    with pytest.raises(ValueError):
        packed_size(12, 1, 5, 4)


def test_fixed_output_has_one_score_only():
    a = [
        dict(target="a", arm="iid", seed=s, round=r, **dict.fromkeys(METRICS, float(s)))
        for r in [0, 1]
        for s in [1, 3]
    ]
    a.extend(
        [
            dict(
                target="a", arm="fixed", seed=-1, round=r, **dict.fromkeys(METRICS, 3.0)
            )
            for r in [0, 1]
        ]
    )
    q = summarize([a], ["fixed", "iid"], [1, 3], 2, [1], ("fixed",))
    np.testing.assert_allclose(q["iid"], 2.0)
    np.testing.assert_allclose(q["fixed"], 3.0)
    with pytest.raises(ValueError):
        summarize([a], ["fixed", "iid"], [1, 3], 2, [1])
