"""Closed-form integrals of the piecewise-constant marginal sampler."""

from __future__ import annotations

import math

import torch


def normal_cross_moment(marginal, code):
    """Compute E[Z h(Z)] under the generator, including genes with point masses."""
    p, means = marginal.components(code)
    p = p.double()
    t = marginal.templates
    count = t.shape[2]
    # Inverse CDF at every interval boundary, including atoms at 0 or 1.
    edges = torch.arange(count + 1, dtype=torch.float64, device=p.device) / count
    ends = 1 - p.flip(1).cumsum(1).flip(1)
    q = (ends[..., None] + p[..., None] * edges).clamp(0, 1)
    d = torch.special.ndtri(q)
    phi = torch.exp(-0.5 * d.square()) / math.sqrt(2 * math.pi)
    area = (t * (phi[..., :-1] - phi[..., 1:])).sum(2)
    return (means * area).sum(1).clamp_min(0).to(code)


def factor_normal(noise, common, loading, slope):
    """Unit variance factors with prescribed first-order cross moments."""
    norm = torch.linalg.vector_norm(loading, dim=1)
    denom = torch.maximum(slope, norm)
    coef = torch.where(
        (slope > 0)[:, None],
        loading / denom.clamp_min(torch.finfo(loading.dtype).tiny)[:, None],
        0.0,
    )
    independent = (1 - coef.square().sum(1)).clamp_min(0).sqrt()
    return common @ coef.T + noise * independent
