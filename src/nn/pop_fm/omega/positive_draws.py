"""Conditional uncertainty for nonnegative population means with rare nonzeros."""

import numpy as np


def positive(mu, sd, seeds, style):
    """Match a nonnegative scalar's first two moments before projection."""
    if mu.shape != sd.shape or mu.ndim != 1 or np.any(mu < 0) or np.any(sd < 0):
        raise ValueError("Invalid moments")
    if style not in ("two", "gamma", "atom"):
        raise ValueError("Unknown positive moment family")
    out = np.tile(mu, (len(seeds), 1)).astype(float)
    # Avoid extreme importance weights around zero.
    keep = (mu > 1e-9) & (sd > 1e-9)
    a = mu[keep]
    b = sd[keep]
    rate = (a / b) ** 2
    valid = (rate > 1e-6) & (rate < 1e8)
    use = np.flatnonzero(keep)[valid]
    rate = rate[valid]
    size = a[valid] / rate
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng([22400, int(seed)])
        if style == "two":
            w = (rng.random(len(rate)) < rate / (1 + rate)) * (1 + rate)
        elif style == "gamma":
            w = rng.gamma(rate)
        else:
            w = rng.poisson(rate)
        out[i, use] = w * size
    return out


def asymmetric(op, mu, innovation, mask, steps=32):
    """Project to affine constraints and a per-gene interval around the inverse."""
    sd = op.codec.noise
    low = np.minimum(mu, 9.211 - mu).clip(0)
    lower = -np.where(mask, mu, low) / sd
    upper = np.where(mask, 9.211 - mu, low) / sd
    v = innovation / sd
    for _ in range(steps):
        w = op.project(v)
        v = np.clip(w, lower, upper)
        if np.max(abs(w - v)) < 1e-8:
            break
    return (mu + v * sd).clip(0, 9.211)


def draw(op, mu, seeds, style, threshold=4.0, steps=32):
    if style in ("normal", "poisson"):
        return op.draw(mu, style, seeds)
    if (
        threshold <= 0
        or steps < 1
        or not len(seeds)
        or not np.isfinite(mu).all()
        or np.any((mu < 0) | (mu > 9.211))
    ):
        raise ValueError("Expected finite means in range")
    sigma = op.prior.sd
    baseline = op.prior.baseline
    mask = (baseline / sigma.clip(1e-8)) ** 2 < threshold
    b = op.codec
    mask[b.order[: b.limit]] = False
    change = op.innovations(mu, "normal", seeds)
    sd = sigma[mask] * np.sqrt(((mu[mask] + 1e-5) / (baseline[mask] + 1e-5)).clip(0, 3))
    change[:, mask] = positive(mu[mask], sd, seeds, style) - mu[mask]
    return asymmetric(op, mu, change, mask, steps)
