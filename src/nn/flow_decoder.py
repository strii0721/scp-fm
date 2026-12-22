"""Conditional single-cell flow matching decoder conditioned only via cross-attention to P."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.nn.pop_reduction import population_mean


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
    """Single-cell conditional velocity field ``v_psi(x_u, u; P)`` with strictly no cell-cell attention.

    Supports three parameterizations:
    - ``v_skip``: velocity with a trainable per-feature diagonal path from the noisy cell.
    - ``param_mode="v"``: directly predicts velocity ``v`` via linear output projection.
    - ``param_mode="x1"``: predicts clean endpoint ``x_1_hat = x1_lowrank + diag_gate * x_u`` with
      a full-rank elementwise transport gate so ``6,836+``-D Gaussian noise can be cleanly removed,
      deriving the conditional velocity as ``(x_1_hat - x_u) / max(1 - u, 1e-3)``.
    """

    def __init__(
        self,
        gene_dim: int,
        num_centers: int = 32,
        latent_dim: int = 512,
        model_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        param_mode: str = "v",
    ) -> None:
        super().__init__()
        if param_mode not in ("v", "x1", "v_skip"):
            raise ValueError(f"Unsupported param_mode: {param_mode!r}")
        self.gene_dim = int(gene_dim)
        self.num_slots = int(num_centers) + 1
        self.model_dim = int(model_dim)
        self.param_mode = param_mode
        self.zero_gate = False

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

        if self.param_mode == "v_skip":
            self.stats_in = nn.Linear(2, self.model_dim)
            self.velocity_gate = nn.Linear(self.model_dim, self.gene_dim)
            nn.init.zeros_(self.velocity_gate.weight)
            nn.init.constant_(self.velocity_gate.bias, -1.0)
        if self.param_mode == "x1":
            # Preserve per-cell raw magnitude alongside LayerNorm(x_u) and add full-rank skip transport.
            self.stats_in = nn.Linear(2, self.model_dim)
            self.p0_gate_proj = nn.Linear(latent_dim, self.model_dim)
            self.diag_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.model_dim, self.gene_dim),
            )

    def enable_zero_gate(self) -> None:
        """Add Bernoulli detection and conditional expression heads to the velocity model."""
        if self.param_mode == "x1" or self.zero_gate:
            raise ValueError("Expected a velocity decoder without existing expression heads")
        self.detection_head = nn.Linear(self.model_dim, self.gene_dim)
        self.expression_head = nn.Linear(self.model_dim, self.gene_dim)
        self.zero_gate = True

    def _hidden(
        self, x_u: torch.Tensor, u: torch.Tensor, pop_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if u.ndim == 1:
            u = u[:, None].expand(x_u.shape[0], x_u.shape[1])
        t_emb = self.time_mlp(sinusoidal_time_embedding(u, self.model_dim))
        h = self.x_in(self.x_norm(x_u)) + t_emb
        if self.param_mode in ("x1", "v_skip"):
            mu_u = x_u.mean(dim=-1, keepdim=True)
            std_u = x_u.std(dim=-1, keepdim=True, correction=0)
            h = h + self.stats_in(torch.cat([mu_u, std_u], dim=-1))

        pop_kv = self.pop_proj(pop_emb) + self.slot_pos
        for blk in self.blocks:
            h = blk(h, pop_kv)
        return self.out_norm(h), t_emb

    def _projection(self, h: torch.Tensor, x_u: torch.Tensor) -> torch.Tensor:
        out = self.out_proj(h)
        if self.param_mode == "v_skip":
            # The input-dependent diagonal term can remove noise outside the
            # column space of the low-dimensional final linear projection.
            out = out + self.velocity_gate(h) * x_u
        return out

    def _expression(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detection logits and strictly positive conditional amounts."""
        return self.detection_head(h), F.softplus(self.expression_head(h))

    def predict_x1(self, x_u: torch.Tensor, u: torch.Tensor, pop_emb: torch.Tensor) -> torch.Tensor:
        """Predict clean terminal expression ``x_1`` given ``(x_u, u, P)``."""
        h, t_emb = self._hidden(x_u, u, pop_emb)
        out = self._projection(h, x_u)
        if self.param_mode != "x1":
            u_view = u[:, None, None] if u.ndim == 1 else u.unsqueeze(-1)
            return x_u + (1.0 - u_view) * out
        u_view = u[:, None, None] if u.ndim == 1 else u.unsqueeze(-1)
        gate_ctx = t_emb + self.p0_gate_proj(pop_emb[:, 0:1, :])
        diag_gate = u_view * torch.sigmoid(self.diag_mlp(gate_ctx))
        return out + diag_gate * x_u

    def forward(self, x_u: torch.Tensor, u: torch.Tensor, pop_emb: torch.Tensor) -> torch.Tensor:
        """Predict single-cell conditional velocity field ``v_psi(x_u, u; P)`` of shape ``(B, M, G)``."""
        if self.param_mode != "x1":
            h, _ = self._hidden(x_u, u, pop_emb)
            return self._projection(h, x_u)
        x1_hat = self.predict_x1(x_u, u, pop_emb)
        u_view = u[:, None, None] if u.ndim == 1 else u.unsqueeze(-1)
        denom = (1.0 - u_view).clamp_min(1e-2)
        return (x1_hat - x_u) / denom

    def compute_flow_loss(
        self,
        x_target: torch.Tensor,
        pop_emb: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return the velocity or endpoint loss without the auxiliary gate term."""
        return self.loss_components(x_target, pop_emb, generator)[0]

    def loss_components(
        self,
        x_target: torch.Tensor,
        pop_emb: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        cell_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate both losses on the same interpolant, with no Bernoulli sampling."""
        bsz, n_cells, n_genes = x_target.shape
        x_0 = torch.randn(
            (bsz, n_cells, n_genes), device=x_target.device, dtype=x_target.dtype, generator=generator
        )
        u = torch.rand((bsz, n_cells), device=x_target.device, dtype=x_target.dtype, generator=generator)
        u_view = u.unsqueeze(-1)
        x_u = (1.0 - u_view) * x_0 + u_view * x_target

        if self.param_mode != "x1":
            v_target = x_target - x_0
            h, _ = self._hidden(x_u, u, pop_emb)
            flow = population_mean(
                F.mse_loss(self._projection(h, x_u), v_target, reduction="none"), cell_mask
            )
            if not self.zero_gate:
                return flow, flow.new_zeros(())
            logits, amount = self._expression(h)
            detected = (x_target > 0).to(x_target.dtype)
            gate = population_mean(
                F.binary_cross_entropy_with_logits(logits, detected, reduction="none"), cell_mask
            )
            # All genes of real cells count in the denominator, including undetected genes.
            gate = gate + population_mean(detected * (amount - x_target).square(), cell_mask)
            return flow, gate

        x1_pred = self.predict_x1(x_u, u, pop_emb)
        # Balanced weighting preserves early/mid trajectory capacity while sharpening endpoint denoising.
        weight = 1.0 + u_view
        per_cell_mse = (x1_pred - x_target).pow(2)
        loss = (weight * per_cell_mse).mean()
        return loss, loss.new_zeros(())

    @torch.no_grad()
    def sample(
        self,
        pop_emb: torch.Tensor,
        num_cells: int,
        num_steps: int = 30,
        method: str = "heun",
        clamp_nonneg: bool = True,
        noise: torch.Tensor | None = None,
        gate_uniform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate ``num_cells`` conditionally independent expression profiles from ``pop_emb``."""
        bsz = pop_emb.shape[0]
        shape = (bsz, int(num_cells), self.gene_dim)
        if method not in {"heun", "euler"} or num_steps < 1:
            raise ValueError("Expected heun/euler and a positive number of steps")
        if noise is not None and noise.shape != shape:
            raise ValueError("Invalid noise shape")
        if self.zero_gate:
            if method != "heun":
                raise ValueError("The zero gate requires Heun integration")
            if (
                gate_uniform is None
                or gate_uniform.shape != shape
                or gate_uniform.device != pop_emb.device
                or not gate_uniform.is_floating_point()
                or not ((gate_uniform >= 0) & (gate_uniform < 1)).all()
            ):
                raise ValueError("Expected independent gate_uniform draws in [0, 1) matching the noise")
        elif gate_uniform is not None:
            raise ValueError("gate_uniform requires an enabled zero gate")
        x = noise if noise is not None else torch.randn(shape, device=pop_emb.device, dtype=pop_emb.dtype)
        n_steps = max(1, int(num_steps))
        dt = 1.0 / float(n_steps)
        for step in range(n_steps):
            u0 = torch.full((bsz, num_cells), step * dt, device=pop_emb.device, dtype=pop_emb.dtype)
            if self.zero_gate and step == n_steps - 1:
                # Replace the final integration step. The two heads see x at (n-1)/n.
                h, _ = self._hidden(x, u0, pop_emb)
                logits, amount = self._expression(h)
                return torch.where(gate_uniform < logits.sigmoid(), amount, 0.0)
            if self.param_mode == "x1" and step == n_steps - 1:
                # Exact endpoint projection on final step prevents 1/(1-u) discretization overshoot.
                x = self.predict_x1(x, u0, pop_emb)
                break
            v0 = self.forward(x, u0, pop_emb)
            if method == "heun":
                x_euler = x + dt * v0
                u1_val = min(1.0 - 1e-3, (step + 1) * dt) if self.param_mode == "x1" else (step + 1) * dt
                u1 = torch.full((bsz, num_cells), u1_val, device=pop_emb.device, dtype=pop_emb.dtype)
                v1 = self.forward(x_euler, u1, pop_emb)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0
        if clamp_nonneg:
            x = F.relu(x)
        return x
