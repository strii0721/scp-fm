"""A shared stochastic MLP trained on top of a frozen population encoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.nn.pop_encoder import PopulationEncoder


def _fp32(device):
    # The model must not silently change the process-wide matmul policy.
    if device.type == "cuda" and torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("EXP_009 requires FP32 matrix products with TF32 disabled")
    return torch.autocast(device.type, enabled=False)


def _valid_cells(x, lengths, minimum):
    if lengths.shape != (x.size(0),) or lengths.dtype != torch.long or lengths.device != x.device:
        raise ValueError("Expected one integer length per population on the same device")
    valid = (lengths >= minimum) & (lengths <= x.size(1))
    # Lengths are produced by the CPU sampler. Check its invariant without a
    # device-to-host transfer on each GPU training step.
    if lengths.is_cuda:
        torch._assert_async(valid.all(), "Invalid population lengths")
    elif not valid.all():
        raise ValueError("Invalid population lengths")
    return torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]


def _target_kernel(distances, lengths):
    """Return the exponent factor −1/(2σ²) and mean off-diagonal kernel per target."""
    n = distances.size(1)
    i, j = torch.triu_indices(n, n, offset=1, device=distances.device)
    pairs = distances[:, i, j]
    valid = j[None, :] < lengths[:, None]
    pairs = pairs.masked_fill(~valid, torch.inf)
    count = lengths * (lengths - 1) // 2
    ordered = pairs.sort(dim=1).values
    middle = torch.stack(((count - 1) // 2, count // 2), dim=1)
    bandwidth_sq = ordered.gather(1, middle).mean(dim=1)

    # Repeated cells can give a zero median. Use the mean positive distance
    # squared, falling back to unit bandwidth for a constant target.
    positive = valid & (pairs > 0)
    fallback = pairs.masked_fill(~positive, 0).sum(1) / positive.sum(1).clamp_min(1)
    fallback = torch.where(fallback > 0, fallback, torch.ones_like(fallback))
    bandwidth_sq = torch.where(bandwidth_sq > 0, bandwidth_sq, fallback)
    factor = -0.5 / bandwidth_sq
    # Each unordered pair occurs twice in the full off-diagonal sum.
    yy = (pairs * factor[:, None]).exp().sum(1) / count
    return factor[:, None, None], yy


def gaussian_mmd2(generated, target, lengths):
    """Average Gaussian MMD² across conditions, with no within-sample self pairs.

    The generated population is dense. Each right-padded target contributes
    only its first lengths[b] cells. The finite-sample estimate may be negative.
    """
    if (
        generated.ndim != 3
        or target.ndim != 3
        or generated.size(0) != target.size(0)
        or generated.size(2) != target.size(2)
        or min(generated.size(1), target.size(1)) < 2
    ):
        raise ValueError("Expected two batches of populations with at least two cells each")
    with _fp32(generated.device):
        m = generated.size(1)
        x = generated.float()
        valid = _valid_cells(target, lengths, 2)
        y = target.detach().float().masked_fill(~valid[:, :, None], 0)
        # Gram products avoid a [batch, cells, cells, genes] allocation.
        xx = torch.bmm(x, x.transpose(1, 2))
        yy = torch.bmm(y, y.transpose(1, 2))
        xy = torch.bmm(x, y.transpose(1, 2))
        nx = xx.diagonal(dim1=1, dim2=2)
        ny = yy.diagonal(dim1=1, dim2=2)
        dyy = (ny[:, :, None] + ny[:, None, :] - 2 * yy).clamp_min(0)
        factor, mean_yy = _target_kernel(dyy, lengths)
        dxx = (nx[:, :, None] + nx[:, None, :] - 2 * xx).clamp_min(0)
        dxy = (nx[:, :, None] + ny[:, None, :] - 2 * xy).clamp_min(0)
        kxx = (dxx * factor).exp()
        kxy = (dxy * factor).exp().masked_fill(~valid[:, None, :], 0)
        self_sum = kxx.diagonal(dim1=1, dim2=2).sum(1)
        mean_xx = (kxx.sum((1, 2)) - self_sum) / (m * (m - 1))
        mean_xy = kxy.sum((1, 2)) / (m * lengths)
        return (mean_xx + mean_yy - 2 * mean_xy).mean()


class MLPDecoder(nn.Module):
    """Map the population and each cell's independent noise to nonnegative expression."""

    def __init__(self, population_dim, gene_dim, width, hidden, blocks):
        super().__init__()
        self.gene_dim = gene_dim
        self.population_dim = population_dim
        # A single weight matrix gives exactly the initialization of Linear([P, z]).
        self.input = nn.Linear(population_dim + gene_dim, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, hidden),
                nn.SiLU(),
                nn.Linear(hidden, width),
            )
            for _ in range(blocks)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, gene_dim), nn.ReLU())

    def forward(self, population, noise):
        if (
            noise.ndim != 3
            or noise.size(0) != population.size(0)
            or noise.size(2) != self.gene_dim
        ):
            raise ValueError("Noise must have shape [populations, cells, genes]")
        wp, wz = self.input.weight.split((self.population_dim, self.gene_dim), dim=1)
        context = F.linear(population.flatten(1), wp, self.input.bias)
        h = context[:, None, :] + F.linear(noise, wz)
        for block in self.blocks:
            h = h + block(h)
        return self.output(h)


class FrozenPopulationMLP(nn.Module):
    """EXP_009 reuses one EXP_002 encoder and trains only the MLP."""

    def __init__(self, encoder: PopulationEncoder, gene_dim, model_cfg, mlp_cfg):
        super().__init__()
        slots = model_cfg.get("num_centers", 32) + 1
        width = model_cfg.get("latent_dim", 512)
        if (encoder.gene_dim, encoder.num_centers + 1, encoder.latent_dim) != (
            gene_dim,
            slots,
            width,
        ):
            raise ValueError("Encoder dimensions do not match the supplied model configuration")
        self.encoder = encoder.requires_grad_(False).eval()
        self.decoder = MLPDecoder(slots * width, gene_dim, **mlp_cfg)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode(self, x_pool, lengths=None):
        with _fp32(x_pool.device):
            x = x_pool.float()
            if lengths is None:
                return self.encoder(x)
            # Both feature networks are cellwise. Mask the numerator before
            # averaging and divide by each group's own number of sampled cells.
            valid = _valid_cells(x, lengths, 1)[:, :, None]
            keys, values = self.encoder.compute_keys_and_values(x)
            kappa = self.encoder.compute_kernel_weights(keys)
            weights = torch.cat((torch.ones_like(x[..., :1]), kappa), dim=2)
            weights = weights.masked_fill(~valid, 0)
            values = values.masked_fill(~valid, 0)
            total = torch.bmm(weights.transpose(1, 2), values)
            pooled = torch.cat((weights.sum(1).unsqueeze(-1), total), dim=2)
            return pooled / lengths[:, None, None]

    def losses(self, batch, generator):
        pairs, lengths = batch
        x, y = pairs.unbind(dim=1)
        population = self.encode(x, lengths)
        noise = torch.randn(x.shape, generator=generator, device=x.device)
        generated = self.decoder(population, noise)
        loss = gaussian_mmd2(generated, y, lengths)
        return loss, loss.new_zeros(())

    @torch.no_grad()
    def reconstruct_from_population(
        self, x_pool, num_cells, num_steps=None, method=None, *, noise=None
    ):
        """Accept the shared evaluator's ODE arguments and generate in one pass."""
        shape = (x_pool.size(0), num_cells, self.decoder.gene_dim)
        if num_cells < 1:
            raise ValueError("At least one generated cell is required")
        if noise is None:
            noise = torch.randn(shape, device=x_pool.device)
        elif noise.shape != shape:
            raise ValueError("Invalid noise shape")
        return self.decoder(self.encode(x_pool), noise)
