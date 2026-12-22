"""Stage-one training on a single population, conditional on its own representation."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from src.nn.baselines import MeanEncoder
from src.nn.flow_decoder import ConditionalFlowDecoder
from src.nn.pop_encoder import PopulationEncoder


class PopAutoencoder(nn.Module):
    def __init__(self, gene_dim: int, model_cfg: dict[str, Any], method: str = "pop"):
        super().__init__()
        c = model_cfg
        centers, width = c.get("num_centers", 32), c.get("latent_dim", 512)
        hidden, layers = c.get("enc_hidden_dim", 768), c.get("enc_layers", 2)
        # Identical initial decoder parameters across methods for a fixed seed.
        self.decoder = ConditionalFlowDecoder(
            gene_dim=gene_dim,
            num_centers=centers,
            latent_dim=width,
            model_dim=c.get("dec_model_dim", 512),
            num_layers=c.get("dec_layers", 3),
            num_heads=c.get("dec_heads", 8),
            mlp_ratio=c.get("dec_mlp_ratio", 2.0),
            param_mode=c.get("dec_param_mode", "v"),
        )
        if method == "pop":
            self.encoder = PopulationEncoder(
                gene_dim,
                centers,
                width,
                hidden,
                layers,
                use_fourier_features=c.get("use_fourier_features", False),
                fourier_dim=c.get("fourier_dim", 256),
                fourier_sigma=c.get("fourier_sigma", 1.0),
                normalize_keys=c.get("normalize_keys", False),
            )
        elif method in {"raw", "nonlinear"}:
            self.encoder = MeanEncoder(
                gene_dim,
                centers + 1,
                width,
                c.get("nonlinear_hidden_dim", hidden),
                layers,
                method == "nonlinear",
            )
        else:
            raise ValueError(f"Unknown population representation: {method}")
        # Initialize the new heads last to preserve both baseline initializations.
        if c.get("zero_gate", False):
            self.decoder.enable_zero_gate()

    def encode(self, x: torch.Tensor, return_weights: bool = False):
        if return_weights:
            if not isinstance(self.encoder, PopulationEncoder):
                raise ValueError("Kernel weights only exist for Pop-FM")
            return self.encoder(x, return_weights=True)
        return self.encoder(x)

    def losses(
        self, cells: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flow, gate, orth = self.loss_components(cells, generator)
        return flow + gate, orth

    def loss_components(
        self, cells: torch.Tensor, generator: torch.Generator, *,
        target: torch.Tensor | None = None, cell_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        population = self.encoder(cells) if cell_mask is None else self.encoder(cells, cell_mask=cell_mask)
        flow, gate = self.decoder.loss_components(
            cells if target is None else target, population, generator, cell_mask=cell_mask
        )
        orth = (
            self.encoder.orthogonality_loss()
            if isinstance(self.encoder, PopulationEncoder)
            else flow.new_zeros(())
        )
        return flow, gate, orth

    @torch.no_grad()
    def reconstruct_from_population(
        self,
        x_pool: torch.Tensor,
        num_cells: int,
        num_steps: int = 30,
        method: str = "heun",
        clamp_nonneg: bool = True,
        noise: torch.Tensor | None = None,
        gate_uniform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.decoder.sample(
            self.encoder(x_pool), num_cells, num_steps, method, clamp_nonneg, noise, gate_uniform
        )
