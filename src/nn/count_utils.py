"""Transform shared-gene counts or unrounded means using the full library size."""

import torch


def log_cp10k(counts: torch.Tensor) -> torch.Tensor:
    """Normalize across all D entries before excluding the aggregate last entry."""
    if counts.dtype not in (torch.float32, torch.float64):
        counts = counts.float()
    totals = counts.sum(-1, keepdim=True)
    scale = 10_000.0 / torch.where(totals == 0, 1.0, totals)
    return torch.log1p(counts[..., :-1] * scale).float()
