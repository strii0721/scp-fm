"""Perturbation triple condition encoder p = (identity, dose, context) for SC-FM."""

from __future__ import annotations

import torch
import torch.nn as nn


DOSE_MODE_VOCAB: dict[str, int] = {
    "control": 0,
    "knockdown": 1,
    "knockout": 2,
    "overexpression": 3,
}


class PerturbationConditionEncoder(nn.Module):
    """Encode perturbation condition triple ``p = (identity, dose, context)``.

    For target gene identity ``i`` (supporting zero-shot unseen perturbation genes), binds the
    gene's structural weights from the frozen Stage-1 ``PopAutoencoder`` together with its basal
    control distribution statistics ``(mean, std)`` extracted from ``X_0``.
    """

    def __init__(
        self,
        gene_dim: int,
        gene_feature_dim: int,
        model_dim: int = 512,
        num_dose_modes: int = 4,
        num_contexts: int = 16,
    ) -> None:
        super().__init__()
        self.gene_dim = int(gene_dim)
        self.gene_feature_dim = int(gene_feature_dim)
        self.model_dim = int(model_dim)
        # Index num_contexts is reserved for unseen / unknown context fallback.
        self.unk_context_idx = int(num_contexts)

        # +2 captures basal control (mu_0, sigma_0) of target gene i in X_0.
        self.identity_proj = nn.Sequential(
            nn.LayerNorm(self.gene_feature_dim + 2),
            nn.Linear(self.gene_feature_dim + 2, self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )
        self.ctrl_identity_token = nn.Parameter(torch.randn(1, self.model_dim) * 0.02)

        self.dose_mode_emb = nn.Embedding(num_dose_modes, self.model_dim)
        self.dose_val_mlp = nn.Sequential(
            nn.Linear(1, self.model_dim // 2),
            nn.SiLU(),
            nn.Linear(self.model_dim // 2, self.model_dim),
        )
        self.dose_fuse = nn.Sequential(
            nn.LayerNorm(self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )

        self.context_emb = nn.Embedding(num_contexts + 1, self.model_dim)
        self.global_fuse = nn.Sequential(
            nn.Linear(self.model_dim * 3, self.model_dim),
            nn.LayerNorm(self.model_dim),
            nn.SiLU(),
            nn.Linear(self.model_dim, self.model_dim),
        )

    @staticmethod
    def build_gene_features_from_stage1(pop_ae: nn.Module) -> torch.Tensor:
        """Extract frozen per-gene structural descriptors ``(G, d_gene)`` from Stage-1 weights.

        Concatenates Stage-1 encoder key-input weights, encoder value-input weights, and decoder
        output projection weights so unseen target genes inherit full co-expression priors.
        """
        enc_key_w = pop_ae.encoder.key_mlp.net[0].weight.detach().t()  # (G, enc_hidden)
        val_in_w = pop_ae.encoder.value_mlp.net[0].weight.detach()[:, : pop_ae.encoder.gene_dim].t()
        dec_out_w = pop_ae.decoder.out_proj.weight.detach()  # (G, dec_model_dim)
        feats = torch.cat([enc_key_w, val_in_w, dec_out_w], dim=-1)
        return feats.float().clone()

    def forward(
        self,
        gene_features: torch.Tensor,
        x_ctrl: torch.Tensor,
        target_gene_idx: torch.Tensor,
        dose_mode_idx: torch.Tensor,
        dose_value: torch.Tensor,
        context_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(c_vec: (B, d_model), c_tokens: (B, 3, d_model))`` for perturbation triple."""
        bsz = target_gene_idx.shape[0]
        is_ctrl = target_gene_idx < 0
        safe_idx = target_gene_idx.clamp(min=0, max=self.gene_dim - 1)

        g_feat = gene_features[safe_idx].to(dtype=x_ctrl.dtype, device=x_ctrl.device)
        batch_arange = torch.arange(bsz, device=x_ctrl.device)
        # Extract basal control mean & std for target gene i from X_0: (B, N_0, G) -> (B,).
        ctrl_col = x_ctrl[batch_arange, :, safe_idx]  # (B, N_0)
        basal_mu = ctrl_col.mean(dim=1, keepdim=True)
        basal_std = ctrl_col.std(dim=1, unbiased=False, keepdim=True)

        id_in = torch.cat([g_feat, basal_mu, basal_std], dim=-1)
        tok_identity = self.identity_proj(id_in)
        tok_identity = torch.where(
            is_ctrl[:, None],
            self.ctrl_identity_token.to(dtype=tok_identity.dtype).expand(bsz, -1),
            tok_identity,
        )

        safe_dose_mode = dose_mode_idx.clamp(min=0, max=self.dose_mode_emb.num_embeddings - 1)
        tok_dose = self.dose_fuse(
            self.dose_mode_emb(safe_dose_mode) + self.dose_val_mlp(dose_value.to(dtype=x_ctrl.dtype).unsqueeze(-1))
        )

        safe_ctx = context_idx.clamp(min=0, max=self.unk_context_idx)
        tok_context = self.context_emb(safe_ctx)

        c_tokens = torch.stack([tok_identity, tok_dose, tok_context], dim=1)  # (B, 3, d_model)
        c_vec = self.global_fuse(torch.cat([tok_identity, tok_dose, tok_context], dim=-1))
        return c_vec, c_tokens
