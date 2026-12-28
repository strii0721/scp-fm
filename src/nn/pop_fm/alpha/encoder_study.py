"""Matched encoder variants and bidirectional retrieval training."""

import copy

import torch
from torch import nn

from .baselines import MeanEncoder
from .pop_encoder import PopulationEncoder


class ProductEncoder(PopulationEncoder):
    """Replace E[w v] by E[w] E[v], retaining both marginal means."""

    def forward(self, x):
        p = super().forward(x)
        weights = p[:, :, :1]
        return torch.cat((weights, weights * p[:, :1, 1:]), dim=-1)


class FixedWeightEncoder(PopulationEncoder):
    """The value tower retains its trainable normalization; the keys cannot change."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.frozen_norm = copy.deepcopy(self.input_norm).requires_grad_(False)
        self.key_mlp.requires_grad_(False)
        self.key_norm.requires_grad_(False)
        self.centers.requires_grad_(False)
        self.log_tau.requires_grad_(False)

    def compute_keys_and_values(self, x):
        k = self.key_norm(self.key_mlp(self.frozen_norm(x)))
        return k, self.value_mlp(self.input_norm(x))


def build_encoder(cfg, method, seed):
    model = cfg["model"]
    genes = cfg["preprocess"]["expected_genes"]
    centers, width = model["num_centers"], model["latent_dim"]
    if model["use_fourier_features"] or model["normalize_keys"]:
        raise ValueError("The study requires the unmodified alpha encoder")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if method == "nonlinear":
            return MeanEncoder(
                genes,
                centers + 1,
                width,
                cfg["study"]["nonlinear_hidden"],
                model["enc_layers"],
                True,
            )
        cls = {
            "full": PopulationEncoder,
            "product": ProductEncoder,
            "single": PopulationEncoder,
            "fixed": FixedWeightEncoder,
        }[method]
        encoder = cls(
            gene_dim=genes,
            num_centers=centers,
            latent_dim=width,
            hidden_dim=model["enc_hidden_dim"],
            num_mlp_layers=model["enc_layers"],
        )
        if method == "single":
            # Slice after initialization, so even the first kernel is identical.
            encoder.num_centers = 1
            encoder.centers = nn.Parameter(encoder.centers[:1].detach().clone())
            encoder.log_tau = nn.Parameter(encoder.log_tau[:1].detach().clone())
    return encoder


def encode(model, populations, mixed=False):
    """[batch, task, pool, level, cell, gene] -> [..., flattened code]."""
    with torch.autocast(populations.device.type, dtype=torch.bfloat16, enabled=mixed):
        p = model(populations.flatten(0, 3))
    return p.float().reshape(*populations.shape[:4], -1)


def retrieval_loss(codes, order=None):
    """One squared Frobenius distance matrix, with both pools used as queries."""
    a, b = codes.unbind(dim=2)
    d = (a.unsqueeze(3) - b.unsqueeze(2)).square().sum(-1)
    rows = torch.stack((d, d.transpose(-1, -2)), dim=2)
    # A mean of zero is a tie across all candidates: use uniform logits.
    scale = rows.mean(-1, keepdim=True)
    logits = -rows / torch.where(scale == 0, torch.ones_like(scale), scale)
    correct = logits.diagonal(dim1=-2, dim2=-1)
    if order is not None:
        logits = torch.gather(logits, -1, order)
    return torch.logsumexp(logits, dim=-1) - correct
