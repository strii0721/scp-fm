"""Cell posterior and cross-attention backbone shared with EXP_013."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.nn.flow_decoder import _CrossAttentionFlowBlock


def _positive(raw: torch.Tensor) -> torch.Tensor:
    # Protect log and division even if a mixed-precision projection is very negative.
    return F.softplus(raw.float()).clamp_min(torch.finfo(torch.float32).eps)


class _ConditionalCellBackbone(nn.Module):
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

    def posterior(self, x: torch.Tensor, pop_emb: torch.Tensor):
        """Return the mean and diagonal standard deviation of q(z | x, P)."""
        h = self.posterior_block(
            self.cell_in(x), self.pop_proj(pop_emb) + self.slot_pos
        )
        mu, raw = self.posterior_head(h).chunk(2, dim=-1)
        return mu.float(), _positive(raw)

    def _decode_hidden(self, z: torch.Tensor, pop_emb: torch.Tensor):
        kv = self.pop_proj(pop_emb) + self.slot_pos
        h = z
        for block in self.blocks:
            h = block(h, kv)
        return self.out_norm(h)
