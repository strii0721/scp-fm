"""Latent population distribution calibration loss L_cal for Stage-2 SC-FM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentPopulationCalibrationLoss(nn.Module):
    """Multi-scale unbiased MMD^2 plus slot-wise mean and covariance alignment in P-space.

    Operates on condition-grouped 1-step secant terminal embeddings ``P_1_hat`` and ground-truth
    Stage-1 embeddings ``P_1`` of shape ``(B_cond, K_pop, S+1, d_p)``.
    """

    def __init__(
        self,
        mmd_scales: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
        cov_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.mmd_scales = tuple(float(s) for s in mmd_scales)
        self.cov_weight = float(cov_weight)

    def _group_unbiased_mmd2(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute unbiased multi-scale RBF MMD^2 for ``x, y`` shaped ``(K, D)``."""
        k_num = x.shape[0]
        if k_num < 2:
            return F.mse_loss(x, y)

        d_xx = torch.cdist(x, x, p=2).pow(2)
        d_yy = torch.cdist(y, y, p=2).pow(2)
        d_xy = torch.cdist(x, y, p=2).pow(2)

        with torch.no_grad():
            tri_idx = torch.triu_indices(k_num, k_num, offset=1, device=y.device)
            med_sq = d_yy[tri_idx[0], tri_idx[1]].median().clamp_min(1e-4)

        eye = torch.eye(k_num, device=x.device, dtype=torch.bool)
        denom = float(k_num * (k_num - 1))
        total = x.new_zeros(())
        for scale in self.mmd_scales:
            gamma = 1.0 / (2.0 * (scale ** 2) * med_sq)
            k_xx = torch.exp(-gamma * d_xx).masked_fill(eye, 0.0)
            k_yy = torch.exp(-gamma * d_yy).masked_fill(eye, 0.0)
            k_xy = torch.exp(-gamma * d_xy)
            mmd2 = k_xx.sum() / denom + k_yy.sum() / denom - 2.0 * k_xy.mean()
            total = total + mmd2
        return (total / float(len(self.mmd_scales))).clamp_min(0.0)

    def forward(self, p_pred: torch.Tensor, p_true: torch.Tensor) -> torch.Tensor:
        """Compute ``L_cal(P_1^sec, P_1)`` over ``(B_cond, K_pop, S+1, d_p)``."""
        if p_pred.ndim == 3:
            p_pred = p_pred.unsqueeze(1)
            p_true = p_true.unsqueeze(1)

        b_cond, k_pop, n_slots, d_p = p_pred.shape
        pred_f = p_pred.float()
        true_f = p_true.float()

        # First moment across K_pop draws and slot-level structure mean MSE.
        mean_pred = pred_f.mean(dim=1)  # (B_cond, S+1, d_p)
        mean_true = true_f.mean(dim=1)
        loss_mean = F.mse_loss(mean_pred, mean_true)

        if k_pop < 2:
            return loss_mean

        flat_pred = pred_f.reshape(b_cond, k_pop, n_slots * d_p)
        flat_true = true_f.reshape(b_cond, k_pop, n_slots * d_p)
        mmd_acc = pred_f.new_zeros(())
        for b in range(b_cond):
            mmd_acc = mmd_acc + self._group_unbiased_mmd2(flat_pred[b], flat_true[b])
        loss_mmd = mmd_acc / float(b_cond)

        # Cross-slot norm covariance alignment across K_pop population draws.
        slot_norm_pred = pred_f.norm(dim=-1)  # (B_cond, K_pop, S+1)
        slot_norm_true = true_f.norm(dim=-1)
        sp_c = slot_norm_pred - slot_norm_pred.mean(dim=1, keepdim=True)
        st_c = slot_norm_true - slot_norm_true.mean(dim=1, keepdim=True)
        cov_pred = torch.bmm(sp_c.transpose(1, 2), sp_c) / float(max(1, k_pop - 1))
        cov_true = torch.bmm(st_c.transpose(1, 2), st_c) / float(max(1, k_pop - 1))
        loss_cov = F.mse_loss(cov_pred, cov_true)

        return loss_mmd + loss_mean + self.cov_weight * loss_cov
