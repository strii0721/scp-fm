"""Joint Pop-FM Autoencoder combining PopulationEncoder and ConditionalFlowDecoder."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.nn.flow_decoder import ConditionalFlowDecoder
from src.nn.pop_encoder import PopulationEncoder


class PopAutoencoder(nn.Module):
    """Distribution-preserving population autoencoder with disjoint-pair consistency."""

    def __init__(self, gene_dim: int, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        num_centers = int(model_cfg.get("num_centers", 32))
        latent_dim = int(model_cfg.get("latent_dim", 512))
        self.encoder = PopulationEncoder(
            gene_dim=gene_dim,
            num_centers=num_centers,
            latent_dim=latent_dim,
            hidden_dim=int(model_cfg.get("enc_hidden_dim", 768)),
            num_mlp_layers=int(model_cfg.get("enc_layers", 2)),
            use_fourier_features=bool(model_cfg.get("use_fourier_features", False)),
            fourier_dim=int(model_cfg.get("fourier_dim", 256)),
            fourier_sigma=float(model_cfg.get("fourier_sigma", 1.0)),
            normalize_keys=bool(model_cfg.get("normalize_keys", False)),
        )
        self.decoder = ConditionalFlowDecoder(
            gene_dim=gene_dim,
            num_centers=num_centers,
            latent_dim=latent_dim,
            model_dim=int(model_cfg.get("dec_model_dim", 512)),
            num_layers=int(model_cfg.get("dec_layers", 3)),
            num_heads=int(model_cfg.get("dec_heads", 8)),
            mlp_ratio=float(model_cfg.get("dec_mlp_ratio", 2.0)),
            param_mode=str(model_cfg.get("dec_param_mode", "v")),
        )

    def encode(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x, return_weights=return_weights)

    @torch.no_grad()
    def reconstruct_from_population(
        self,
        x_pool: torch.Tensor,
        num_cells: int,
        num_steps: int = 30,
        method: str = "heun",
        clamp_nonneg: bool = True,
    ) -> torch.Tensor:
        """Encode ``x_pool`` to ``P`` and sample ``num_cells`` expression profiles."""
        pop_emb = self.encoder(x_pool)
        return self.decoder.sample(
            pop_emb=pop_emb,
            num_cells=num_cells,
            num_steps=num_steps,
            method=method,
            clamp_nonneg=clamp_nonneg,
        )

    def compute_training_losses(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        lambda_orth: float = 0.05,
        lambda_cons: float = 0.5,
        lambda_anchor: float = 0.0,
        cons_mode: str = "mse",
        symmetric_cross_decode: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute joint decoder FM, key orthogonality, anchor, and consistency losses."""
        pop_a, keys_a = self.encoder(x_a, return_keys=True)
        pop_b, keys_b = self.encoder(x_b, return_keys=True)

        if symmetric_cross_decode:
            # Cross-subset decoding forces P to capture distribution geometry rather than exact cells.
            loss_dec = 0.5 * (
                self.decoder.compute_flow_loss(x_b, pop_a)
                + self.decoder.compute_flow_loss(x_a, pop_b)
            )
        else:
            loss_dec = self.decoder.compute_flow_loss(x_a, pop_a)

        loss_orth = self.encoder.orthogonality_loss()
        if cons_mode == "cosine":
            # Scale-invariant cosine consistency avoids shrinking ||P|| toward zero.
            loss_cons = (
                1.0
                - F.cosine_similarity(
                    pop_a.float().flatten(1),
                    pop_b.float().flatten(1),
                    dim=-1,
                    eps=1e-8,
                )
            ).mean()
        else:
            loss_cons = F.mse_loss(pop_a, pop_b)

        if float(lambda_anchor) > 0.0:
            loss_anchor = self.encoder.manifold_anchor_loss(torch.cat([keys_a, keys_b], dim=1))
        else:
            loss_anchor = loss_dec.new_zeros(())

        total = (
            loss_dec
            + float(lambda_orth) * loss_orth
            + float(lambda_cons) * loss_cons
            + float(lambda_anchor) * loss_anchor
        )
        return {
            "loss": total,
            "loss_dec": loss_dec,
            "loss_orth": loss_orth,
            "loss_cons": loss_cons,
            "loss_anchor": loss_anchor,
        }
