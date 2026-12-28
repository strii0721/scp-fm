"""End-to-end two-stage SCP-FM model unifying frozen Pop-FM and Stage-2 SC-FM."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.nn.pop_fm.alpha.pop_autoencoder import PopAutoencoder
from src.nn.sc_fm.calibration_loss import LatentPopulationCalibrationLoss
from src.nn.sc_fm.condition_encoder import PerturbationConditionEncoder
from src.nn.sc_fm.secant_flow import (
    EMAVelocityModel,
    SecantVelocityNet,
    compute_sc_fm_losses,
)


class SCPFMModel(nn.Module):
    """Secant Calibrated Population Flow Matching (SCP-FM) model."""

    def __init__(
        self,
        pop_ae: PopAutoencoder,
        sc_cfg: dict[str, Any],
        num_contexts: int = 16,
    ) -> None:
        super().__init__()
        self.pop_ae = pop_ae
        # Stage-1 Pop-FM encoder & decoder are frozen during Stage-2 SC-FM training.
        for param in self.pop_ae.parameters():
            param.requires_grad_(False)
        self.pop_ae.eval()

        gene_features = PerturbationConditionEncoder.build_gene_features_from_stage1(pop_ae)
        self.register_buffer("gene_features", gene_features)

        latent_dim = pop_ae.encoder.latent_dim
        num_centers = pop_ae.encoder.num_centers
        model_dim = int(sc_cfg.get("model_dim", latent_dim))

        self.cond_encoder = PerturbationConditionEncoder(
            gene_dim=pop_ae.encoder.gene_dim,
            gene_feature_dim=int(gene_features.shape[1]),
            model_dim=model_dim,
            num_dose_modes=int(sc_cfg.get("num_dose_modes", 4)),
            num_contexts=num_contexts,
        )
        self.secant_net = SecantVelocityNet(
            num_centers=num_centers,
            latent_dim=latent_dim,
            model_dim=model_dim,
            num_layers=int(sc_cfg.get("num_layers", 4)),
            num_heads=int(sc_cfg.get("num_heads", 8)),
            mlp_ratio=float(sc_cfg.get("mlp_ratio", 2.0)),
            dropout=float(sc_cfg.get("dropout", 0.0)),
        )
        self.ema_tracker = EMAVelocityModel(
            self.secant_net,
            decay=float(sc_cfg.get("ema_decay", 0.995)),
        )
        self.cal_loss_fn = LatentPopulationCalibrationLoss(
            mmd_scales=tuple(float(s) for s in sc_cfg.get("cal_mmd_scales", (0.5, 1.0, 2.0, 4.0))),
            cov_weight=float(sc_cfg.get("cal_cov_weight", 0.25)),
        )
        self.max_dyadic_m = int(sc_cfg.get("max_dyadic_m", 5))

    def to(self, *args: Any, **kwargs: Any) -> "SCPFMModel":
        res = super().to(*args, **kwargs)
        # Keep non-nn.Module EMA shadow network synchronized on the same device/dtype.
        self.ema_tracker.ema.to(*args, **kwargs)
        return res

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.cond_encoder.parameters()) + list(self.secant_net.parameters())

    def encode_control_and_target(
        self,
        x_ctrl: torch.Tensor,
        x_pert: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            self.pop_ae.eval()
            p_0 = self.pop_ae.encode(x_ctrl)
            p_1 = self.pop_ae.encode(x_pert)
        return p_0, p_1

    def compute_stage2_losses(
        self,
        x_ctrl: torch.Tensor,
        x_pert: torch.Tensor,
        target_gene_idx: torch.Tensor,
        dose_mode_idx: torch.Tensor,
        dose_value: torch.Tensor,
        context_idx: torch.Tensor,
        b_cond: int,
        k_pop: int,
        lambda_sec: float = 1.0,
        gamma_cal: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        p_0, p_1 = self.encode_control_and_target(x_ctrl, x_pert)
        c_vec, c_tokens = self.cond_encoder(
            gene_features=self.gene_features,
            x_ctrl=x_ctrl,
            target_gene_idx=target_gene_idx,
            dose_mode_idx=dose_mode_idx,
            dose_value=dose_value,
            context_idx=context_idx,
        )
        return compute_sc_fm_losses(
            secant_net=self.secant_net,
            ema_net=self.ema_tracker.ema,
            cal_loss_fn=self.cal_loss_fn,
            p_0=p_0,
            p_1=p_1,
            c_vec=c_vec,
            c_tokens=c_tokens,
            b_cond=b_cond,
            k_pop=k_pop,
            max_dyadic_m=self.max_dyadic_m,
            lambda_sec=lambda_sec,
            gamma_cal=gamma_cal,
        )

    def update_ema(self) -> None:
        self.ema_tracker.update(self.secant_net)

    @torch.no_grad()
    def predict_perturbation(
        self,
        x_ctrl: torch.Tensor,
        target_gene_idx: torch.Tensor,
        dose_mode_idx: torch.Tensor,
        dose_value: torch.Tensor,
        context_idx: torch.Tensor,
        num_cells: int,
        secant_steps: int = 1,
        decode_ode_steps: int = 30,
        decode_method: str = "heun",
        clamp_nonneg: bool = True,
        use_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate perturbed single-cell population ``(B, num_cells, G)`` and latent ``P_1^sec``."""
        self.eval()
        self.pop_ae.eval()
        p = self.pop_ae.encode(x_ctrl)
        c_vec, c_tokens = self.cond_encoder(
            gene_features=self.gene_features,
            x_ctrl=x_ctrl,
            target_gene_idx=target_gene_idx,
            dose_mode_idx=dose_mode_idx,
            dose_value=dose_value,
            context_idx=context_idx,
        )
        net = self.ema_tracker.ema if use_ema else self.secant_net
        n_sec = max(1, int(secant_steps))
        dt = 1.0 / float(n_sec)
        bsz = p.shape[0]
        d_tensor = torch.full((bsz,), dt, device=p.device, dtype=p.dtype)
        for s in range(n_sec):
            t_tensor = torch.full((bsz,), s * dt, device=p.device, dtype=p.dtype)
            p = p + dt * net(p, t_tensor, d_tensor, c_vec, c_tokens)

        x_hat = self.pop_ae.decoder.sample(
            pop_emb=p,
            num_cells=num_cells,
            num_steps=decode_ode_steps,
            method=decode_method,
            clamp_nonneg=clamp_nonneg,
        )
        return x_hat, p
