"""Re-express the spectral block relative to the population's own location."""

import numpy as np

modes = ("fixed", "gaussian", "phase", "both")


def convert(op, x, mu, var, mode, inverse=False):
    """An exact change of coordinates at specified means and variances.

    The variance can be an approximation from a sparse covariance block. The
    same approximation must be used to invert the transformation.
    """
    if (
        mode not in modes
        or mu.shape != var.shape
        or mu.shape[-1] * 2 != op.width
        or x.shape != (*mu.shape[:-1], op.width)
        or not all(np.isfinite(z).all() for z in [x, mu, var])
        or np.min(var) < -1.0e-7
    ):
        raise ValueError("Invalid spectral moments")
    if mode == "fixed":
        return x
    var = var.clip(0)
    v, a, b, p, q = op.coefficients
    t, u = np.split(x.astype(float), 2, -1)
    cs = np.cos(mu)
    sn = np.sin(mu)
    damp = np.exp(-0.5 * var)
    h = 0.5 * b * (mu**2 + var - v) - a
    if mode == "gaussian":
        sign = 1 if inverse else -1
        return np.concatenate(
            [t + sign * (sn * damp - b * mu) / p, u + sign * (cs * damp + h) / q], -1
        )
    offset = (0.5 * b * (var - v) - a) if mode == "phase" else -damp
    if inverse:
        sin = t * p
        cos = u * q - offset
        left = cs * sin + sn * cos - b * mu
        right = cs * cos - sn * sin + h
    else:
        sin = t * p + b * mu
        cos = u * q - h
        left = cs * sin - sn * cos
        right = cs * cos + sn * sin + offset
    return np.concatenate([left / p, right / q], -1)


def moments(op, q, cov):
    """Means and marginal variances along fixed spectral directions."""
    w = op.axes / op.scale[:, None]
    return (q - op.center) @ w, np.sum(w * (cov @ w), axis=-2)
