"""Permutation-invariant kernel response PopulationEncoder."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CellMLP(nn.Module):
    """Cell-independent MLP with LayerNorm and SiLU activations."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        cur_dim = in_dim
        for _ in range(max(1, n_layers - 1)):
            layers.append(nn.Linear(cur_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            cur_dim = hidden_dim
        layers.append(nn.Linear(cur_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PopulationEncoder(nn.Module):
    """Encode an unordered cell population ``X in R^{B x N x G}`` into ``P in R^{B x (S+1) x d}``.

    Row 0 holds the empirical mean of cell value embeddings, while rows ``1..S`` hold
    unnormalized Gaussian kernel weighted sums anchored at ``S`` learnable key centers
    ``q_1..q_S`` with learnable bandwidths ``tau_1..tau_S``.
    """

    def __init__(
        self,
        gene_dim: int,
        num_centers: int = 32,
        latent_dim: int = 512,
        hidden_dim: int = 768,
        num_mlp_layers: int = 2,
        use_fourier_features: bool = False,
        fourier_dim: int = 256,
        fourier_sigma: float = 1.0,
        normalize_keys: bool = False,
    ) -> None:
        super().__init__()
        self.gene_dim = int(gene_dim)
        self.num_centers = int(num_centers)
        self.latent_dim = int(latent_dim)
        self.use_fourier_features = bool(use_fourier_features)
        self.normalize_keys = bool(normalize_keys)

        self.input_norm = nn.LayerNorm(self.gene_dim)
        self.key_mlp = _CellMLP(self.gene_dim, hidden_dim, self.latent_dim, n_layers=num_mlp_layers)
        self.key_norm = nn.LayerNorm(self.latent_dim)

        if self.use_fourier_features:
            if fourier_dim % 2 != 0:
                raise ValueError(f"fourier_dim must be even, got {fourier_dim}")
            proj = torch.randn(self.gene_dim, fourier_dim // 2) * float(fourier_sigma)
            self.register_buffer("fourier_proj", proj)
            val_in_dim = self.gene_dim + fourier_dim
        else:
            self.register_buffer("fourier_proj", None)
            val_in_dim = self.gene_dim

        self.value_mlp = _CellMLP(val_in_dim, hidden_dim, self.latent_dim, n_layers=num_mlp_layers)

        init_q = torch.randn(self.num_centers, self.latent_dim)
        if self.num_centers <= self.latent_dim:
            nn.init.orthogonal_(init_q)
        else:
            init_q = F.normalize(init_q, dim=-1)

        if self.normalize_keys:
            self.centers = nn.Parameter(F.normalize(init_q, dim=-1))
            self.log_tau = nn.Parameter(torch.full((self.num_centers,), math.log(0.45)))
        else:
            self.centers = nn.Parameter(init_q * math.sqrt(self.latent_dim) * 0.25)
            self.log_tau = nn.Parameter(torch.full((self.num_centers,), math.log(math.sqrt(self.latent_dim))))

    def compute_keys_and_values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-cell key vectors ``k`` and value vectors ``v`` of shape ``(B, N, d)``."""
        x_norm = self.input_norm(x)
        k = self.key_norm(self.key_mlp(x_norm))
        if self.normalize_keys:
            k = F.normalize(k, dim=-1, eps=1e-6)
        if self.use_fourier_features and self.fourier_proj is not None:
            angles = 2.0 * math.pi * (x_norm @ self.fourier_proj)
            ff = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
            v_in = torch.cat([x_norm, ff], dim=-1)
        else:
            v_in = x_norm
        v = self.value_mlp(v_in)
        return k, v

    def _effective_centers_fp32(self) -> torch.Tensor:
        q_f = self.centers.float()
        if self.normalize_keys:
            return F.normalize(q_f, dim=-1, eps=1e-6)
        return q_f

    def compute_kernel_weights(self, keys: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized Gaussian kernel activations ``kappa_s(k_i)`` of shape ``(B, N, S)``."""
        k_f = keys.float()
        q_f = self._effective_centers_fp32()
        log_tau_f = self.log_tau.float()
        if self.normalize_keys:
            k_f = F.normalize(k_f, dim=-1, eps=1e-6)
            dist_sq = (2.0 - 2.0 * torch.matmul(k_f, q_f.t())).clamp_min(0.0)
            tau_clamped = log_tau_f.clamp(math.log(0.10), math.log(1.5))
        else:
            k_sq = (k_f * k_f).sum(dim=-1, keepdim=True)
            q_sq = (q_f * q_f).sum(dim=-1).view(1, 1, self.num_centers)
            dot = torch.matmul(k_f, q_f.t())
            dist_sq = (k_sq + q_sq - 2.0 * dot).clamp_min(0.0)
            tau_clamped = log_tau_f.clamp(-4.0, 6.0)
        inv_two_tau_sq = 0.5 * torch.exp(-2.0 * tau_clamped).view(1, 1, self.num_centers)
        return torch.exp(-dist_sq * inv_two_tau_sq)

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
        return_keys: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Encode population ``x: (B, N, G)`` into ``P: (B, S+1, d)``."""
        keys, values = self.compute_keys_and_values(x)
        kappa = self.compute_kernel_weights(keys)  # (B, N, S) in fp32
        p0 = values.mean(dim=1, keepdim=True)  # (B, 1, d)
        # Unnormalized weighted mean across cells preserves subpopulation mass ratios.
        n_cells = max(1, x.shape[1])
        ps = (torch.einsum("bns,bnd->bsd", kappa, values.float()) / float(n_cells)).to(values.dtype)
        pop_emb = torch.cat([p0, ps], dim=1)  # (B, S+1, d)
        if return_weights and return_keys:
            return pop_emb, kappa, keys
        if return_weights:
            return pop_emb, kappa
        if return_keys:
            return pop_emb, keys
        return pop_emb

    def orthogonality_loss(self) -> torch.Tensor:
        """Dispersal penalty encouraging key centers ``q_1..q_S`` to specialize without collapsing."""
        if self.num_centers <= 1:
            return self.centers.new_zeros((), dtype=torch.float32)
        q_hat = F.normalize(self.centers.float(), dim=-1, eps=1e-8)
        eye = torch.eye(self.num_centers, device=q_hat.device, dtype=q_hat.dtype)
        denom = float(self.num_centers * (self.num_centers - 1))

        gram_raw = q_hat @ q_hat.t()
        off_raw = gram_raw * (1.0 - eye)
        loss_raw = (off_raw * off_raw).sum() / denom

        if not self.normalize_keys:
            return loss_raw

        # Mean-centered spherical dispersal spreads centers along orthogonal directions inside the cell cone.
        q_diff = q_hat - q_hat.mean(dim=0, keepdim=True)
        spread_floor = 0.1 * F.relu(0.15 - q_diff.norm(dim=-1)).mean()
        q_centered = F.normalize(q_diff, dim=-1, eps=1e-8)
        gram_cen = q_centered @ q_centered.t()
        off_cen = gram_cen * (1.0 - eye)
        loss_cen = (off_cen * off_cen).sum() / denom
        return loss_cen + spread_floor

    def manifold_anchor_loss(self, keys: torch.Tensor) -> torch.Tensor:
        """Pull centers ``q_1..q_S`` onto occupied cell manifold keys without coupling cells.

        Detaching ``keys`` keeps ``f_omega(x_i)`` purely cell-independent and preserves O(1/N)
        finite-sample unbiasedness.
        """
        k_det = keys.detach().float().reshape(-1, self.latent_dim)
        q_f = self._effective_centers_fp32()
        if self.normalize_keys:
            k_det = F.normalize(k_det, dim=-1, eps=1e-6)
            dist_sq = (2.0 - 2.0 * torch.matmul(k_det, q_f.t())).clamp_min(0.0)
        else:
            k_sq = (k_det * k_det).sum(dim=-1, keepdim=True)
            q_sq = (q_f * q_f).sum(dim=-1).view(1, self.num_centers)
            dot = torch.matmul(k_det, q_f.t())
            dist_sq = (k_sq + q_sq - 2.0 * dot).clamp_min(0.0)

        center_to_cell = dist_sq.min(dim=0).values.mean()
        cell_to_center = dist_sq.min(dim=1).values.mean()
        return center_to_cell + 0.25 * cell_to_center
