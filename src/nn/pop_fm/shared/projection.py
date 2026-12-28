"""Estimate within-condition components using training cells only."""

import math

import numpy as np
import torch


@torch.inference_mode()
def training_components(x, pools, budget, device, block):
    """Stream blocks to bound GPU memory even with a very large control pool."""
    n, g = x.shape
    sum_x = torch.zeros(g, dtype=torch.float64, device=device)
    cov = torch.zeros(g, g, dtype=torch.float64, device=device)
    means = []
    pos = 0
    for ids in pools:
        total = torch.zeros_like(sum_x)
        for i in range(pos, pos + len(ids), block):
            y = torch.tensor(
                x[i : min(i + block, pos + len(ids))],
                device=device,
                dtype=torch.float64,
            )
            cov.addmm_(y.T, y)
            total += y.sum(0)
        pos += len(ids)
        means.append(total / math.sqrt(len(ids)))
        sum_x += total
    if pos != n:
        raise ValueError("Incomplete training pools")
    mu = torch.stack(means)
    cov.addmm_(mu.T, mu, alpha=-1.0)
    cov /= n
    r = min((math.isqrt(8 * budget + 1) - 3) // 2, g)
    values, v = torch.linalg.eigh(cov)
    vals = values[-r:].flip(0).clamp_min(0)
    v = v[:, -r:].flip(1)
    d = (cov.diag() - (v.square() * vals).sum(1)).clamp_min(0)
    location = (sum_x / n).float()
    lengths = []
    for i in range(0, n, block):
        h = (torch.as_tensor(x[i : i + block], device=device) - location) @ v.float()
        lengths.append(torch.linalg.vector_norm(h, dim=1).cpu().numpy())
    pc = {
        k: a.float().cpu().numpy()
        for k, a in {
            "location": location,
            "residual": d,
            "loadings": v,
            "variance": vals,
        }.items()
    }
    return pc, np.concatenate(lengths)
