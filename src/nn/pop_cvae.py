"""Population-conditioned, cell-wise VAE with a point mass at zero and a Gamma density."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.nn.flow_decoder import _CrossAttentionFlowBlock
from src.nn.pop_reduction import population_mean


def _positive(raw: torch.Tensor) -> torch.Tensor:
    # Protect log and division even if a mixed-precision projection is very negative.
    return F.softplus(raw.float()).clamp_min(torch.finfo(torch.float32).eps)


def expression_nll(
    target: torch.Tensor, logits: torch.Tensor, mean: torch.Tensor, shape: torch.Tensor,
    *, cell_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average the exact mixed log likelihood over all cells and genes."""
    detected = target > 0
    binary = population_mean(
        F.binary_cross_entropy_with_logits(logits, detected.float(), reduction="none"), cell_mask
    )
    # Never evaluate log(0), even on the branch masked out of the backward pass.
    x = torch.where(detected, target.float(), 1.0)
    rate = shape / mean
    gamma = rate * x + torch.lgamma(shape) - shape * rate.log() - (shape - 1) * x.log()
    return binary + population_mean(torch.where(detected, gamma, 0.0), cell_mask)


class ConditionalCellVAE(nn.Module):
    """A single latent vector per cell conditions all its gene distributions."""

    def __init__(self, gene_dim: int, model_cfg: dict):
        super().__init__()
        c = model_cfg
        self.gene_dim = gene_dim
        self.model_dim = width = c.get("dec_model_dim", 512)
        self.num_slots = c.get("num_centers", 32) + 1
        population_dim = c.get("latent_dim", 512)
        heads = c.get("dec_heads", 8)
        ratio = c.get("dec_mlp_ratio", 2.0)
        self.pop_proj = (
            nn.Identity()
            if population_dim == width
            else nn.Linear(population_dim, width)
        )
        self.slot_pos = nn.Parameter(torch.randn(1, self.num_slots, width) * 0.02)
        self.cell_in = nn.Linear(gene_dim, width)
        self.posterior_block = _CrossAttentionFlowBlock(width, heads, ratio)
        self.posterior_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width)
        )
        self.blocks = nn.ModuleList(
            _CrossAttentionFlowBlock(width, heads, ratio)
            for _ in range(c.get("dec_layers", 3))
        )
        self.out_norm = nn.LayerNorm(width)
        self.detection_head = nn.Linear(width, gene_dim)
        self.mean_head = nn.Linear(width, gene_dim)
        self.shape_head = nn.Linear(width, gene_dim)

    def posterior(self, x: torch.Tensor, pop_emb: torch.Tensor):
        """Return the mean and diagonal standard deviation of q(z | x, P)."""
        h = self.posterior_block(
            self.cell_in(x), self.pop_proj(pop_emb) + self.slot_pos
        )
        mu, raw = self.posterior_head(h).chunk(2, dim=-1)
        return mu.float(), _positive(raw)

    def decode(self, z: torch.Tensor, pop_emb: torch.Tensor):
        """Return detection logits, positive-expression means and Gamma shapes."""
        kv = self.pop_proj(pop_emb) + self.slot_pos
        h = z
        for block in self.blocks:
            h = block(h, kv)
        h = self.out_norm(h)
        return (
            self.detection_head(h).float(),
            _positive(self.mean_head(h)),
            _positive(self.shape_head(h)),
        )

    def loss_components(
        self, x_target: torch.Tensor, pop_emb: torch.Tensor, generator: torch.Generator,
        *, cell_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One reparameterized sample. Divide both terms by the number of genes."""
        mu, sigma = self.posterior(x_target, pop_emb)
        eps = torch.randn(
            mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
        )
        params = self.decode(mu + sigma * eps, pop_emb)
        with torch.autocast(x_target.device.type, enabled=False):
            nll = expression_nll(x_target, *params, cell_mask=cell_mask)
            kl = 0.5 * (mu.square() + sigma.square() - 1 - 2 * sigma.log())
            return nll, population_mean(kl.sum(dim=-1), cell_mask) / self.gene_dim

    @torch.no_grad()
    def sample(
        self,
        pop_emb: torch.Tensor,
        noise: torch.Tensor,
        *,
        detection_rng: np.random.Generator,
        gamma_rng: np.random.Generator,
    ) -> torch.Tensor:
        """Decode external standard-normal draws without consulting the posterior."""
        if (
            noise.ndim != 3
            or noise.shape[0] != pop_emb.shape[0]
            or noise.shape[2] != self.model_dim
        ):
            raise ValueError("Expected one latent vector per generated cell")
        if detection_rng.bit_generator is gamma_rng.bit_generator:
            raise ValueError(
                "Use independent random streams for detection and Gamma draws"
            )
        logits, mean, shape = self.decode(noise, pop_emb)
        prob = logits.sigmoid().cpu().numpy()
        if not np.isfinite(prob).all():
            raise FloatingPointError("Non-finite detection probability")
        detected = detection_rng.random(prob.shape, dtype=np.float32) < prob
        k = shape.cpu().numpy()[detected].astype(np.float64)
        m = mean.cpu().numpy()[detected].astype(np.float64)
        # NumPy parameterizes Gamma by scale, the reciprocal of the specified rate.
        values = gamma_rng.gamma(shape=k, scale=m / k)
        if not np.isfinite(values).all() or (values > np.finfo(np.float32).max).any():
            raise FloatingPointError("Invalid Gamma expression draw")
        result = np.zeros(prob.shape, dtype=np.float32)
        # Only undetected genes should be exactly zero after conversion to float32.
        result[detected] = np.maximum(values, np.finfo(np.float32).tiny)
        return torch.from_numpy(result).to(pop_emb.device)
