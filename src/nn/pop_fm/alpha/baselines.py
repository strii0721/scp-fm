"""Mean-based controls for the Pop-FM comparisons."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.nn.pop_fm.alpha.pop_encoder import _CellMLP


class MeanEncoder(nn.Module):
    """Preserve only expression means, or average nonlinear features of the same width.

    Zero-padding is an injective fixed adapter for pseudobulk, not a learned encoder.
    A constant occupies the first coordinate of both matrices, as in Pop-FM.
    """

    def __init__(self, gene_dim: int, slots: int, width: int, hidden: int, layers: int, nonlinear: bool):
        super().__init__()
        self.num_centers, self.latent_dim = slots - 1, width
        self.features = slots * width - 1
        if not nonlinear and gene_dim > self.features:
            raise ValueError("Not enough coordinates for the raw feature means")
        self.phi = (
            nn.Sequential(
                nn.LayerNorm(gene_dim),
                _CellMLP(gene_dim, hidden, self.features, layers),
                nn.SiLU(),
            )
            if nonlinear
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 0:
            raise ValueError("Cannot encode an empty population")
        values = self.phi(x).mean(dim=1, dtype=torch.float32)
        flat = F.pad(values, (0, self.features - values.size(1)))
        return F.pad(flat, (1, 0), value=1.0).reshape(x.size(0), -1, self.latent_dim)
