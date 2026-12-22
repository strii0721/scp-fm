"""Permutation-invariant kernel response PopulationEncoder."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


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

    The leading column stores mean weights. Each remaining entry is a mean
    of per-cell products, with no normalization by the total kernel mass.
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

        self.value_mlp = _CellMLP(val_in_dim, hidden_dim, self.latent_dim - 1, n_layers=num_mlp_layers)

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
            self.log_tau = nn.Parameter(
                torch.full((self.num_centers,), math.log(math.sqrt(self.latent_dim)))
            )

    def compute_keys_and_values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-cell key vectors ``k`` and value vectors ``v`` with widths d and d-1."""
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
        *,
        cell_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Encode population ``x: (B, N, G)`` into ``P: (B, S+1, d)``."""
        keys, values = self.compute_keys_and_values(x)
        if x.size(1) == 0:
            raise ValueError("Cannot encode an empty population")
        # Keep the empirical means in FP32 even when the MLP uses autocast.
        with torch.autocast(x.device.type, enabled=False):
            kappa = self.compute_kernel_weights(keys)
            weights = torch.cat([torch.ones_like(x[..., :1], dtype=torch.float32), kappa], dim=2)
            values = values.float()
            if cell_mask is None:
                moments = torch.bmm(weights.transpose(1, 2), values) / x.size(1)
                means = weights.mean(dim=1)
            else:
                if cell_mask.shape != x.shape[:2] or cell_mask.dtype != torch.bool:
                    raise ValueError("Expected a boolean mask over cells")
                # Mask the constant column too. Zero expression can be a real observation.
                weights = weights.masked_fill(~cell_mask.unsqueeze(-1), 0)
                size = cell_mask.sum(dim=1, keepdim=True)
                moments = torch.bmm(weights.transpose(1, 2), values) / size.unsqueeze(-1)
                means = weights.sum(dim=1) / size
            pop_emb = torch.cat([means.unsqueeze(-1), moments], dim=2)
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
        return off_raw.square().sum() / denom
