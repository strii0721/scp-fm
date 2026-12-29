"""Target-blind empirical scale and sparse innovation recovery for a population."""

import numpy as np

from src.nn.pop_fm.beta.allocation.pairs import recover_pairs

settings = (
    "single",
    "adaptive_pair",
    "adaptive",
    "global",
    "cap3",
    "cap12",
    "wide",
    "global_fixed",
    "cap3_fixed",
)


def robust_scale(z):
    """Median absolute deviation from zero in standardized measurement units."""
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("Expected a finite table of compressed means")
    if not z.shape[1]:
        return np.ones((len(z), 1))
    return (np.median(abs(z), axis=1, keepdims=True) / 0.6744897501960817).clip(
        1.0, None
    )


def evidence(u, expected, frac, scale):
    """Posterior relative to the zero-event weight for one group of 64 genes.

    u is the matched filter after dividing by the column norm sqrt(frac).
    A latent innovation d produces u = sqrt(frac)*d + noise under that
    support hypothesis. Both prior components are integrated analytically.
    """
    f = np.sqrt(frac)
    s = scale**2
    n = u.shape[-1]
    total = 1 - n * (1 / 12000 + 1 / 4000)
    if total <= 0 or not 0 < frac < 1:
        raise ValueError("Invalid group or compression ratio")

    def component(mean, var, prior):
        t = s + frac * var
        b = u - mean * f
        loglike = 0.5 * (np.log(s / t) + u * u / s - b * b / t) + np.log(prior / total)
        value = mean + var * f * b / t
        return loglike, value

    a = expected.clip(0)
    ln, neg = component(-0.9 * a, 1 + (0.14 * a) ** 2, 1 / 12000)
    lm, other = component(0, 36, 1 / 4000)
    shift = np.maximum(ln.max(-1), lm.max(-1))
    p, q = np.exp(ln - shift[..., None]), np.exp(lm - shift[..., None])
    w = (p + q).sum(-1)
    # Keep both the log probability ratio vs the empty block and E[d|active].
    return shift + np.log(w), (p * neg + q * other) / w[..., None]


def probabilities(scores, mode):
    if mode in ("global", "global_fixed"):
        a = scores.max(-1, keepdims=True).clip(0)
        v = np.exp(scores - a)
        return v / (np.exp(-a) + v.sum(-1, keepdims=True))
    p = np.exp(-np.logaddexp(0, -scores))
    if mode in ("cap3", "cap12", "cap3_fixed"):
        n = 12 if mode == "cap12" else 3
        p = p * (n / p.sum(-1, keepdims=True).clip(n))
    return p


def estimate(b, z, base, mode):
    """Recover a mean innovation before enforcing orthogonality to shared axes."""
    if mode not in settings:
        raise ValueError("Unknown sparse estimator")
    key = b.extra.shape[1]
    start = key + b.exact
    v = z[..., key : b.n_mean].reshape(-1, b.n_mean - key).astype(float)
    bg = b.standardized(base).reshape(len(v), -1)
    r = np.zeros_like(bg)
    r[:, : b.exact] = v[:, : b.exact]
    scale = robust_scale(v[:, b.exact :])[:, None, :]
    if mode == "single" or mode.endswith("_fixed"):
        scale = np.ones_like(scale)
    if mode == "wide":
        scale *= 1.4
    pos = start - key
    odds = []
    info = []
    for lo, hi, w in b.sections:
        if not len(w) or lo == hi:
            continue
        count = (hi - lo) // 64
        q = v[:, pos : pos + count * len(w)].reshape(len(v), count, len(w))
        pos += count * len(w)
        m = bg[:, lo:hi].reshape(len(v), count, 64)
        if mode == "adaptive_pair":
            y = scale * recover_pairs(q / scale, w, m / scale)
            r[:, lo:hi] = y.reshape(len(v), -1)
        else:
            x = q @ w
            f = len(w) / 64.0
            log, d = evidence(x / np.sqrt(f), m, f, scale)
            odds.append(log)
            info.append((lo, hi, w, x, d))
    if pos != v.shape[1]:
        raise ValueError("Measurement dimensions not covered")
    if info:
        p = probabilities(np.concatenate(odds, -1), mode)
        col = 0
        for lo, hi, w, x, d in info:
            end = col + d.shape[1]
            y = d * p[:, col:end, None]
            r[:, lo:hi] = (x + y - (y @ w.T) @ w).reshape(len(v), -1)
            col = end
    out = np.empty_like(r)
    out[:, b.order] = r
    return (out[:, : len(b.avg)] * b.noise).reshape(base.shape)
