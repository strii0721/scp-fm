import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.marginal import refine


def fixture():
    r = np.random.default_rng(5441)
    return r.poisson(2, (47, 126)), r.normal(size=(126, 8)) * 0.15


def parts(a):
    x = np.log1p(a * (10000 / a.sum(1))[:, None])
    return x, np.stack([x.mean(0), (a > 0).mean(0), np.square(x).mean(0)])


@pytest.mark.parametrize("positive", [True, False])
def test_exact_joint_descent(positive):
    x, axes = fixture()
    old = x.copy()
    base, goal = parts(x)
    target = parts(x[:, ::-1])[1]

    def loss(y):
        v, e = parts(y)
        return (
            len(y) ** 2 * ((e - target) ** 2).sum(1) @ np.array([1.0, 0.1, 0.25])
            + 16 * np.square((v - base) @ axes).sum()
        )

    y, trace, moves = refine(
        x, axes, target.ravel(), positive=positive, passes=3, cap=35
    )
    assert moves.sum() > 0 and (np.diff(trace) <= 0).all() and loss(y) < loss(x)
    np.testing.assert_allclose(trace[[0, -1]], [loss(x), loss(y)])
    np.testing.assert_array_equal(old, x)
    np.testing.assert_array_equal(x.sum(1), y.sum(1))
    assert y.min() >= 0 and y.dtype == np.int32
    if positive:
        np.testing.assert_array_equal(x > 0, y > 0)
    np.testing.assert_array_equal(refine(x, axes, goal.ravel())[0], x)
    np.testing.assert_array_equal(
        refine(x, axes, target.ravel(), positive=positive, passes=3, cap=35)[0], y
    )


def test_validate_and_singleton():
    a, w = fixture()
    z = parts(a)[1].ravel()
    for v, t, u, kwargs in [
        (a * 0, w, z, {}),
        (a / 2, w, z, {}),
        (a, w[:-1], z, {}),
        (a, w, z[:-1], {}),
        (a, w, z, dict(passes=-1)),
        (a, w, z, dict(second=np.nan)),
        (a, w, z, dict(cap=0)),
    ]:
        with pytest.raises(ValueError):
            refine(v, t, u, **kwargs)
    np.testing.assert_array_equal(
        refine(a[:1, :1] + 1, w[:1], z[:3], passes=2)[0], a[:1, :1] + 1
    )


@pytest.mark.parametrize("anchor", ["initial", "target"])
def test_population_drift_descent(anchor):
    a, w = fixture()
    x, m = parts(a)
    target = m[:, ::-1].copy()

    def cost(y):
        u, v = parts(y)
        initial = np.square((u - x) @ w).sum() * 16.0
        d = v - target
        origin = m if anchor == "initial" else target
        return initial + len(a) ** 2 * (
            (d * d).sum(1) @ np.array([1.0, 0.1, 0.25])
            + 8 * np.square((v[0] - origin[0]) @ w).sum()
        )

    y, t, n = refine(a, w, target.ravel(), location=8.0, anchor=anchor, passes=3)
    np.testing.assert_allclose(t[[0, -1]], [cost(a), cost(y)])
    assert n.sum() > 0 and cost(y) < cost(a)
    with pytest.raises(ValueError):
        refine(a, w, target.ravel(), anchor="bad")
