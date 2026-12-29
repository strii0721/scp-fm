"""Jointly train the EXP_002 encoder and EXP_009 decoder on Norman."""

import torch
from torch import nn

from src.nn.pop_fm.alpha.pop_autoencoder import build_population_encoder
from src.nn.pop_fm.alpha.mlp.variant_009 import MLPDecoder, gaussian_mmd2


def scdfm_mmd2(generated, target, scales):
    """Average scDFM's signed, off-diagonal MMD² estimates per population.

    scDFM src/script/run.py at 8de47e7, median_sigmas and
    mmd2_unbiased_multi_sigma. Each population has its own set of bandwidths.
    """
    if generated.ndim != 3 or generated.shape != target.shape or target.shape[1] < 2:
        raise ValueError("MMD needs matching batches with at least two cells each")
    with torch.autocast(generated.device.type, enabled=False):
        x, y = generated.float(), target.detach().float()
        n = x.shape[1]
        i, j = torch.triu_indices(n, n, offset=1, device=x.device)
        dyy = torch.cdist(y, y).square()
        # Use torch.median (lower middle value), as in the reference.
        # The two triangles give the same distances. Count each pair once.
        median = dyy[:, i, j].median(dim=1).values.clamp_min(1e-12)
        inv = (2 * median[:, None] * scales[None, :] + 1e-12).reciprocal()

        def kernel_mean(distances, *, within):
            kernel = torch.exp(-distances[:, None] * inv[:, :, None, None])
            if within:
                diag = kernel.diagonal(dim1=-2, dim2=-1).sum(-1)
                return (kernel.sum((-1, -2)) - diag) / (n * (n - 1))
            return kernel.mean((-1, -2))

        xx = kernel_mean(torch.cdist(x, x).square(), within=True)
        yy = kernel_mean(dyy, within=True)
        xy = kernel_mean(torch.cdist(x, y).square(), within=False)
        return (xx + yy - 2 * xy).mean()


class NormanPopulationMLP(nn.Module):
    def __init__(self, gene_dim, model, mlp, scdfm_mmd_scales=None):
        super().__init__()
        self.encoder = build_population_encoder(gene_dim, model)
        dim = (self.encoder.num_centers + 1) * self.encoder.latent_dim
        self.decoder = MLPDecoder(dim, gene_dim, **mlp)
        scales = None
        if scdfm_mmd_scales is not None:
            scales = torch.as_tensor(scdfm_mmd_scales, dtype=torch.float32)
            if (
                scales.shape != (4,)
                or not torch.isfinite(scales).all()
                or (scales <= 0).any()
            ):
                raise ValueError("Expected four positive finite scDFM kernel scales")
        self.register_buffer("scales", scales, persistent=False)

    def forward(self, x, noise):
        # At evaluation the noise can specify more output cells than x contains.
        return self.decoder(self.encoder(x), noise)

    def losses(self, x, generator):
        # EXP_009's U-statistic uses equal group sizes during training.
        noise = torch.randn(x.shape, device=x.device, generator=generator)
        generated = self(x, noise)
        if self.scales is None:
            loss = gaussian_mmd2(generated, x)
        else:
            loss = scdfm_mmd2(generated, x, self.scales)
        return loss, self.encoder.orthogonality_loss()


def build(cfg, gene_dim, device):
    variant = cfg["variant"]
    return NormanPopulationMLP(
        gene_dim, cfg["model"], variant["mlp"], variant.get("scdfm_mmd_scales")
    ).to(device)
