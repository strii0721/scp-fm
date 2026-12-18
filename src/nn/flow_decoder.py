"""Conditional single-cell flow matching decoder conditioned only via cross-attention to P."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal embedding for flow time ``t`` shaped ``(...,)`` -> ``(..., dim)``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
    )
    args = t.unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _CrossAttentionFlowBlock(nn.Module):
    """Cross-attention block where each noisy cell independently queries population slots ``P``."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(dim)
        ffn_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, cell_tokens: torch.Tensor, pop_kv: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(cell_tokens)
        kv = self.norm_kv(pop_kv)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        h = cell_tokens + attn_out
        h = h + self.ffn(self.norm_ffn(h))
        return h


class ConditionalFlowDecoder(nn.Module):
    """Single-cell conditional velocity field ``v_psi(x_u, u; P)`` with strictly no cell-cell attention."""

    def __init__(
        self,
        gene_dim: int,
        num_centers: int = 32,
        latent_dim: int = 512,
        model_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.gene_dim = int(gene_dim)
        self.num_slots = int(num_centers) + 1
        self.model_dim = int(model_dim)

        self.x_norm = nn.LayerNorm(self.gene_dim)
        self.x_in = nn.Sequential(
            nn.Linear(self.gene_dim, self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(self.model_dim, self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )
        self.pop_proj = (
            nn.Identity() if latent_dim == self.model_dim else nn.Linear(latent_dim, self.model_dim)
        )
        # Slot position embedding differentiates row 0 (mean) from rows 1..S (kernel centers).
        self.slot_pos = nn.Parameter(torch.randn(1, self.num_slots, self.model_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [
                _CrossAttentionFlowBlock(
                    dim=self.model_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.model_dim)
        self.out_proj = nn.Linear(self.model_dim, self.gene_dim)

    def forward(self, x_u: torch.Tensor, u: torch.Tensor, pop_emb: torch.Tensor) -> torch.Tensor:
        """Predict single-cell velocity field of shape ``(B, M, G)``.

        Args:
            x_u: Interpolated noisy states ``(B, M, G)``.
            u: Flow time in ``[0, 1]`` with shape ``(B,)`` or ``(B, M)``.
            pop_emb: Population representation ``(B, S+1, d)``.
        """
        if u.ndim == 1:
            u = u[:, None].expand(x_u.shape[0], x_u.shape[1])
        t_emb = self.time_mlp(sinusoidal_time_embedding(u, self.model_dim))
        h = self.x_in(self.x_norm(x_u)) + t_emb
        pop_kv = self.pop_proj(pop_emb) + self.slot_pos
        for blk in self.blocks:
            h = blk(h, pop_kv)
        return self.out_proj(self.out_norm(h))

    def compute_flow_loss(self, x_target: torch.Tensor, pop_emb: torch.Tensor) -> torch.Tensor:
        """Compute linear interpolation flow matching MSE loss on target cells ``x_target``."""
        bsz, n_cells, n_genes = x_target.shape
        x_0 = torch.randn((bsz, n_cells, n_genes), device=x_target.device, dtype=x_target.dtype)
        u = torch.rand((bsz, n_cells), device=x_target.device, dtype=x_target.dtype)
        u_view = u.unsqueeze(-1)
        x_u = (1.0 - u_view) * x_0 + u_view * x_target
        v_target = x_target - x_0
        v_pred = self.forward(x_u, u, pop_emb)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(
        self,
        pop_emb: torch.Tensor,
        num_cells: int,
        num_steps: int = 30,
        method: str = "heun",
        clamp_nonneg: bool = True,
    ) -> torch.Tensor:
        """Generate ``num_cells`` conditionally independent expression profiles from ``pop_emb``."""
        bsz = pop_emb.shape[0]
        x = torch.randn(
            (bsz, int(num_cells), self.gene_dim),
            device=pop_emb.device,
            dtype=pop_emb.dtype,
        )
        dt = 1.0 / float(num_steps)
        for step in range(num_steps):
            u0 = torch.full((bsz, num_cells), step * dt, device=pop_emb.device, dtype=pop_emb.dtype)
            v0 = self.forward(x, u0, pop_emb)
            if method == "heun" and step < num_steps:
                x_euler = x + dt * v0
                u1 = torch.full(
                    (bsz, num_cells),
                    (step + 1) * dt,
                    device=pop_emb.device,
                    dtype=pop_emb.dtype,
                )
                v1 = self.forward(x_euler, u1, pop_emb)
                x = x + 0.5 * dt * (v0 + v1)
            elif method == "euler":
                x = x + dt * v0
            else:
                x = x + 0.5 * dt * (v0 + v0)
        if clamp_nonneg:
            x = F.relu(x)
        return x
