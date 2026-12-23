"""Randomized normal scores for discrete ZINB observations (PopPert A.3)."""

import numpy as np
import torch
from scipy.special import betainc


def intervals(counts, params, bins=32):
    """Compute F(x-1), F(x). The short recurrence and the high tail are equivalent.

    For small counts, reuse a CDF table per column and batch. Larger observations,
    including the aggregate column, use the regularized incomplete beta directly.
    The table size changes only the algorithm, not the supported counts.
    """
    pi, mean, k = (x.double() for x in params)
    q = mean / (mean + k)
    pmf0 = torch.exp(-k * torch.log1p(mean / k))
    col = torch.arange(1, bins, dtype=torch.float64, device=counts.device)
    ratios = (k[..., None] + (col - 1)) * q[..., None] / col
    masses = torch.cat(
        [pmf0[..., None], torch.cumprod(ratios, -1) * pmf0[..., None]], -1
    )
    table = pi[..., None] + (1 - pi)[..., None] * masses.cumsum(-1)
    table = torch.nn.functional.pad(table, (1, 0)).transpose(1, 2)
    positions = counts.clamp(max=bins - 1).long()
    low = torch.gather(table, 1, positions)
    high = torch.gather(table, 1, positions + 1)
    b, n, g = torch.where(counts >= bins)
    if b.numel():
        tail = (
            torch.stack([counts[b, n, g], pi[b, g], mean[b, g], k[b, g]]).cpu().numpy()
        )
        v, inflation, m, r = tail
        cdf = betainc(r, np.stack([v, v + 1]), r / (r + m))
        values = torch.as_tensor(
            inflation + (1.0 - inflation) * cdf, device=counts.device
        )
        low[b, n, g], high[b, n, g] = values.unbind()
    return low, high


def pit_noise(cells, columns, seed, device):
    # As in PopPert's expr_to_gaussian, restart the stream for each fitted group.
    return torch.from_numpy(np.random.RandomState(seed).rand(cells, columns)).to(device)


@torch.no_grad()
def normal_scores(counts, params, uniforms):
    """Interpolate inside each count's CDF jump, even for very small jumps."""
    low, high = intervals(counts, params)
    # Avoid infinite normal scores when the upper tail rounds to exactly one.
    eps = torch.finfo(low.dtype).eps / 2
    prob = low.lerp_(high, uniforms).clamp_(eps, 1.0 - eps)
    return torch.special.ndtri(prob).float()


@torch.no_grad()
def factor_target(scores, rotation, center, scale, residual, eps):
    standardized = (scores - center) / scale
    projected = standardized @ rotation
    return (projected.var(dim=1, correction=0) - residual).clamp_min(eps)
