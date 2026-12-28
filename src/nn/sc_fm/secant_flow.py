"""Step-conditioned Secant Velocity Transformer & Bootstrapped Secant Flow Loss (SC-FM)."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.nn.pop_fm.alpha.flow_decoder import sinusoidal_time_embedding
from src.nn.sc_fm.calibration_loss import LatentPopulationCalibrationLoss


class _SecantBlock(nn.Module):
    """Transformer block over (S+1) population slots with AdaLN-Zero and condition cross-attn."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_cond = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        ffn_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )
        # 6 AdaLN parameters: (shift_sa, scale_sa, gate_sa, shift_ffn, scale_ffn, gate_ffn)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.adaln[1].weight)
        nn.init.zeros_(self.adaln[1].bias)

    def forward(self, x: torch.Tensor, c_mod: torch.Tensor, c_tokens: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaln(c_mod).unsqueeze(1).chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + sc1) + s1
        sa_out, _ = self.self_attn(h1, h1, h1, need_weights=False)
        x = x + g1 * sa_out

        kv = self.norm_cond(c_tokens)
        ca_out, _ = self.cross_attn(self.norm2(x), kv, kv, need_weights=False)
        x = x + ca_out

        h3 = self.norm3(x) * (1.0 + sc2) + s2
        x = x + g2 * self.ffn(h3)
        return x


class SecantVelocityNet(nn.Module):
    """Step-conditioned average secant velocity network ``S_theta(P_t, t, d, p)`` in P-space."""

    def __init__(
        self,
        num_centers: int = 32,
        latent_dim: int = 512,
        model_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_slots = int(num_centers) + 1
        self.latent_dim = int(latent_dim)
        self.model_dim = int(model_dim)

        self.in_proj = nn.Linear(self.latent_dim, self.model_dim)
        self.slot_pos = nn.Parameter(torch.randn(1, self.num_slots, self.model_dim) * 0.02)

        self.time_mlp = nn.Sequential(
            nn.Linear(self.model_dim, self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )
        self.step_mlp = nn.Sequential(
            nn.Linear(self.model_dim, self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )
        self.mod_fuse = nn.Sequential(
            nn.LayerNorm(self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )

        self.blocks = nn.ModuleList(
            [
                _SecantBlock(self.model_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.model_dim)
        self.out_proj = nn.Linear(self.model_dim, self.latent_dim)

    def forward(
        self,
        p_t: torch.Tensor,
        t: torch.Tensor,
        d_step: torch.Tensor,
        c_vec: torch.Tensor,
        c_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Predict average secant velocity ``(B, S+1, d_p)`` over ``[t, t + d_step]``."""
        t_emb = self.time_mlp(sinusoidal_time_embedding(t, self.model_dim))
        d_emb = self.step_mlp(sinusoidal_time_embedding(d_step, self.model_dim))
        c_mod = self.mod_fuse(c_vec + t_emb + d_emb)

        h = self.in_proj(p_t) + self.slot_pos
        for blk in self.blocks:
            h = blk(h, c_mod, c_tokens)
        return self.out_proj(self.out_norm(h))


class EMAVelocityModel:
    """Exponential moving average target network ``S_{theta^-}`` for bootstrapped secant targets."""

    def __init__(self, model: SecantVelocityNet, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: SecantVelocityNet) -> None:
        for ema_p, src_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(src_p.data, alpha=1.0 - self.decay)
        for ema_b, src_b in zip(self.ema.buffers(), model.buffers()):
            ema_b.data.copy_(src_b.data)

    def state_dict(self) -> dict[str, Any]:
        return self.ema.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.ema.load_state_dict(state)


def compute_sc_fm_losses(
    secant_net: SecantVelocityNet,
    ema_net: SecantVelocityNet,
    cal_loss_fn: LatentPopulationCalibrationLoss,
    p_0: torch.Tensor,
    p_1: torch.Tensor,
    c_vec: torch.Tensor,
    c_tokens: torch.Tensor,
    b_cond: int,
    k_pop: int,
    max_dyadic_m: int = 5,
    lambda_sec: float = 1.0,
    gamma_cal: float = 0.5,
    anchor_start: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute Stage-2 SC-FM objectives: L_CFM + lambda_sec * L_sec + gamma_cal * L_cal.

    Args:
        p_0, p_1: Flattened paired population matrices ``(B_cond * K_pop, S+1, d_p)``.
        c_vec, c_tokens: Condition representations aligned with ``p_0, p_1``.
        b_cond: Number of distinct perturbation conditions per batch.
        k_pop: Number of independent population draws per condition (``>= 2`` for unbiased MMD^2).
    """
    bsz = p_0.shape[0]
    device = p_0.device
    dtype = p_0.dtype

    # 1) Local instantaneous velocity matching at d_step = 0.
    t_cfm = torch.rand((bsz,), device=device, dtype=dtype)
    if anchor_start:
        # Give the actual inference starting time one draw per condition.
        t_cfm[::k_pop] = 0
    t_view = t_cfm.view(bsz, 1, 1)
    p_t_cfm = (1.0 - t_view) * p_0 + t_view * p_1
    v_target = p_1 - p_0
    zeros_d = torch.zeros((bsz,), device=device, dtype=dtype)
    v_pred = secant_net(p_t_cfm, t_cfm, zeros_d, c_vec, c_tokens)
    loss_cfm = F.mse_loss(v_pred, v_target)

    # 2) Dyadic step-doubling self-consistent secant loss using stop-gradient EMA target network.
    exp_idx = torch.randint(1, max_dyadic_m + 1, (bsz,), device=device)  # exponent for 2d in {2^-(M-1)..1}
    d_sub = torch.pow(2.0, -exp_idx.to(dtype=dtype))
    two_d = 2.0 * d_sub
    t_sec = torch.rand((bsz,), device=device, dtype=dtype) * (1.0 - two_d)
    if anchor_start:
        t_sec[::k_pop] = 0
    p_t_sec = (1.0 - t_sec.view(bsz, 1, 1)) * p_0 + t_sec.view(bsz, 1, 1) * p_1

    # At smallest step d = 2^{-M}, query instantaneous branch d_sub_eff = 0.
    is_base_level = exp_idx == max_dyadic_m
    d_sub_eff = torch.where(is_base_level, zeros_d, d_sub)

    with torch.no_grad():
        v1 = ema_net(p_t_sec, t_sec, d_sub_eff, c_vec, c_tokens)
        p_mid = p_t_sec + d_sub.view(bsz, 1, 1) * v1
        v2 = ema_net(p_mid, t_sec + d_sub, d_sub_eff, c_vec, c_tokens)
        s_target = 0.5 * (v1 + v2)

    s_pred = secant_net(p_t_sec, t_sec, two_d, c_vec, c_tokens)
    loss_sec = F.mse_loss(s_pred, s_target)

    # 3) Latent 1-step secant terminal distribution calibration loss at (t = 0, d = 1).
    if float(gamma_cal) > 0.0:
        t0 = torch.zeros((bsz,), device=device, dtype=dtype)
        d1 = torch.ones((bsz,), device=device, dtype=dtype)
        p1_sec_hat = p_0 + secant_net(p_0, t0, d1, c_vec, c_tokens)
        loss_cal = cal_loss_fn(
            p1_sec_hat.view(b_cond, k_pop, p_0.shape[1], p_0.shape[2]),
            p_1.view(b_cond, k_pop, p_1.shape[1], p_1.shape[2]),
        )
    else:
        loss_cal = loss_cfm.new_zeros(())

    total = loss_cfm + float(lambda_sec) * loss_sec + float(gamma_cal) * loss_cal
    return {
        "loss": total,
        "loss_cfm": loss_cfm,
        "loss_sec": loss_sec,
        "loss_cal": loss_cal,
    }
