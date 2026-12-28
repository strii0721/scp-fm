"""Apply the same training-row weights to full or rank-restricted population drifts."""

import numpy as np

from src.nn.scp_fm.phi import directions


def apply_weights(field, weights, centers=None):
    a = np.asarray(weights)
    if (
        a.shape[-1] != len(field.y)
        or not np.isfinite(a).all()
        or np.max(abs(a.sum(-1))) > 1.0e-6
    ):
        raise ValueError("Expected centered condition coefficients")
    if centers is None:
        return (a @ field.y) @ field.basis.T
    if centers.shape != (len(field.y), field.width) or not np.isfinite(centers).all():
        raise ValueError("Expected aligned population centers")
    return a @ centers


def raw(model, x, h, p):
    u = model.field.codec
    return np.concatenate(
        [u.model.cross.take(u.model.codec.take(x)), u.hist.take(h), p], axis=-1
    ).astype("f")


def unprojected(model, tr, profiles):
    """Recover the centered training targets immediately before fitting the rank-limited field."""
    f = model.field
    b = f.codec.model
    idx = b.train["idx"]
    real = tr["full"]
    z = raw(model, real, tr["high"], profiles["full"])
    a = model.chart.transform(z[:, 0])
    w = model.chart.transform(z[:, 1:])
    j = model.chart.j + 1
    a[:, j:] += (w.mean(1) - a).mean(0)[j:]
    a += (b.baseline[idx] - real[np.arange(len(idx)), 0, idx])[:, None] * directions(
        f.codec, idx
    )
    values = (a - f.center) * f.scale
    np.testing.assert_allclose(
        np.average(values, axis=0, weights=tr["weights"]), f.mean, atol=2.0e-6
    )
    delta = values - values.mean(0)
    np.testing.assert_allclose(delta @ f.basis, f.y, atol=2.0e-6)
    return delta
