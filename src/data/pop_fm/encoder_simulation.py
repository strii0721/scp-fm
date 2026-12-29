"""Generate populations at fixed means from independent pools of real cells."""

import math

import numpy as np
import torch


def coefficients(spec, device, dtype):
    levels = torch.tensor(spec["levels"], device=device, dtype=dtype)
    signs = torch.tensor([-2, -1, 1, 2], device=device, dtype=dtype)
    other = torch.tensor(spec["covariance"], device=device, dtype=dtype)
    if other.shape != (len(levels), 4) or not torch.all(other.sort().values == signs):
        raise ValueError("Each covariance level must permute the four coefficients")
    t = signs / math.sqrt(10)
    scale = levels.view(1, 1, -1, 1, 1, 1)
    shape = torch.stack(
        (-torch.ones_like(levels), -levels, levels, torch.ones_like(levels)), dim=1
    )
    shape = shape / (2 * (1 + levels.square())).sqrt()[:, None]
    return (
        scale,
        t.view(1, 1, 1, 1, 4, 1),
        (other / math.sqrt(10)).view(1, 1, -1, 1, 4, 1),
        shape.view(1, 1, -1, 1, 4, 1),
    )


def simulate(x, mask, coefs):
    """Each row is a random sample, split into two pools, then into pairs.

    The only gene-specific operation changes the coefficients in the second
    half of a random partition. No gene columns are permuted.
    """
    batch, n, genes = x.shape
    if n % 4 or genes % 2 or mask.shape != (batch, genes):
        raise ValueError("Need two equally sized pools of pairs and equal gene halves")
    levels, t, other, shape = coefs
    left, right = x.reshape(batch, 2, 1, n // 4, 2, genes).split(1, dim=4)
    m, d = (left + right) * 0.5, (left - right) * 0.5
    mu = m.mean(dim=3, keepdim=True)
    result = x.new_empty(batch, 3, 2, levels.numel(), n // 4, 4, genes)
    # mu + a*(m-mu+t*d)
    torch.addcmul(torch.lerp(mu, m, levels), levels * t, d, out=result[:, 0])
    coef = torch.where(mask.view(batch, 1, 1, 1, 1, genes), t, other)
    torch.addcmul(m, coef, d, out=result[:, 1])
    torch.addcmul(m, shape, d, out=result[:, 2])
    return result.flatten(4, 5)


def shuffled(populations, generator):
    """Randomize cell order and each query's candidate order, without labels as inputs."""
    b, tasks, sides, k, n, genes = populations.shape
    opts = {"device": populations.device, "generator": generator}
    row = torch.rand(b, tasks, sides, k, n, **opts).argsort(-1)
    order = torch.rand(b, tasks, sides, k, k, **opts).argsort(-1)
    return torch.gather(
        populations, 4, row[..., None].expand(-1, -1, -1, -1, -1, genes)
    ), order


def balanced_masks(rng, size, genes):
    if genes % 2:
        raise ValueError("Even gene count required")
    mask = np.broadcast_to(np.arange(genes) < genes // 2, (size, genes))
    return rng.permuted(mask, axis=1)
