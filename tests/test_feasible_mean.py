from types import SimpleNamespace

import numpy as np

from src.nn.pop_fm.beta.compact.feasible_mean import MeanBox


def setup_box():
    n = 128
    rng = np.random.default_rng(231)
    w = np.linalg.qr(rng.normal(size=(64, 12)))[0].T
    return SimpleNamespace(
        noise=rng.uniform(0.3, 1.7, n),
        exact=64,
        order=np.arange(n),
        sections=[(64, 128, w)],
        directions=rng.normal(size=(n, 3)),
        depth_index=79,
    )


def test_projection():
    b = setup_box()
    rng = np.random.default_rng(231)
    truth = rng.uniform(0.1, 0.4, (4, 128))
    op = MeanBox(b)
    v = rng.normal(scale=0.5, size=truth.shape)
    raw = truth + v - op.space.project(v)
    for weighted in (False, True):
        u = MeanBox(b, weighted)
        scale = u.scale
        W = np.zeros((128, 76))
        W[:64, :64] = np.eye(64)
        W[64:, 64:] = b.sections[0][2].T / b.noise[64:, None]
        Q = np.column_stack([W, b.directions]) * scale[:, None]
        np.testing.assert_allclose(
            (v @ Q) @ np.linalg.pinv(Q), u.space.project(v), atol=1e-10
        )
        for dykstra in (False, True):
            runs = list(u.runs(raw, (0, 1, 4, 16, 128), dykstra))
            if not dykstra:
                err = np.array(
                    [np.linalg.norm((a - truth) / scale, axis=1) for i, a in runs]
                )
                assert (np.diff(err, axis=0) <= 1.0e-9).all()
            x = runs[-1][1]
            assert x.min() >= 0
            np.testing.assert_allclose(op.space.project(x - raw), 0.0, atol=3e-7)
            np.testing.assert_allclose(u.lower_bound(raw, x), 0.0, atol=1e-11)


def test_infeasible():
    b = setup_box()
    op = MeanBox(b)
    x = np.ones(128)
    x[0] = -1.25
    v = dict(op.runs(x, (4,)))
    assert v[4][0] == 0.0
    assert op.lower_bound(x, v[4]) >= 1.25
