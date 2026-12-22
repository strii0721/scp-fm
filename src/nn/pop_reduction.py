"""Preserve the equal weighting of sampled populations when sizes differ."""

import torch


def population_mean(
    values: torch.Tensor, cell_mask: torch.Tensor | None
) -> torch.Tensor:
    """First average valid cells (and features) within a group, then groups."""
    if cell_mask is None:
        return values.mean()
    if values.shape[:2] != cell_mask.shape or cell_mask.dtype != torch.bool:
        raise ValueError("A boolean mask must match the batch and cell axes")
    if values.ndim > 2:
        values = values.flatten(2).mean(-1)
    sums = values.masked_fill(~cell_mask, 0).sum(dim=1)
    return (sums / cell_mask.sum(dim=1)).mean()
