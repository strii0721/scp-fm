"""Baseline single-cell 1-to-1 autoencoder for Experiment 2 comparison."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleCellAutoencoder(nn.Module):
    """Single-cell 1-to-1 autoencoder lacking population-level context."""

    def __init__(
        self,
        gene_dim: int,
        latent_dim: int = 512,
        hidden_dim: int = 768,
    ) -> None:
        super().__init__()
        self.gene_dim = int(gene_dim)
        self.latent_dim = int(latent_dim)

        self.encoder = nn.Sequential(
            nn.LayerNorm(self.gene_dim),
            nn.Linear(self.gene_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.gene_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        x_hat = self.forward(x)
        return F.mse_loss(x_hat, x)

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, clamp_nonneg: bool = True) -> torch.Tensor:
        out = self.forward(x)
        if clamp_nonneg:
            out = F.relu(out)
        return out
