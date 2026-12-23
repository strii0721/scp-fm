"""Jointly train the EXP_002 encoder and EXP_009 decoder on Norman."""

import torch
from torch import nn

from src.nn.pop_autoencoder import build_population_encoder
from src.nn.variant_009 import MLPDecoder, gaussian_mmd2


class NormanPopulationMLP(nn.Module):
    def __init__(self, gene_dim, model, mlp):
        super().__init__()
        self.encoder = build_population_encoder(gene_dim, model)
        dim = (self.encoder.num_centers + 1) * self.encoder.latent_dim
        self.decoder = MLPDecoder(dim, gene_dim, **mlp)

    def forward(self, x, noise):
        # At evaluation the noise can specify more output cells than x contains.
        return self.decoder(self.encoder(x), noise)

    def losses(self, x, generator):
        # EXP_009's U-statistic uses equal group sizes during training.
        noise = torch.randn(x.shape, device=x.device, generator=generator)
        loss = gaussian_mmd2(self(x, noise), x)
        return loss, self.encoder.orthogonality_loss()


def build(cfg, gene_dim, device):
    return NormanPopulationMLP(gene_dim, cfg["model"], cfg["variant"]["mlp"]).to(device)
