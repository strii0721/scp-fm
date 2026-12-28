"""EXP_009. Train an MLP against the same population used by the frozen encoder."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.nn.pop_fm.alpha.pop_autoencoder import PopAutoencoder


def gaussian_mmd2(generated, target):
    """Signed U-statistic with one Gaussian bandwidth estimated per input."""
    if generated.ndim != 3 or generated.shape != target.shape or target.shape[1] < 2:
        raise ValueError("MMD needs matching batches with at least two cells each")
    with torch.autocast(generated.device.type, enabled=False):
        # Avoid materializing pairwise differences across 6,836 genes.
        x, y = generated.float(), target.detach().float()
        n = x.shape[1]
        i, j = torch.triu_indices(n, n, offset=1, device=x.device)
        xx = torch.bmm(x, x.transpose(1, 2))
        yy = torch.bmm(y, y.transpose(1, 2))
        xy = torch.bmm(x, y.transpose(1, 2))
        nx = xx.diagonal(dim1=1, dim2=2)
        ny = yy.diagonal(dim1=1, dim2=2)
        dxx = (nx[:, i] + nx[:, j] - 2 * xx[:, i, j]).clamp_min(0)
        dyy = (ny[:, i] + ny[:, j] - 2 * yy[:, i, j]).clamp_min(0)
        dxy = (nx[:, :, None] + ny[:, None, :] - 2 * xy).clamp_min(0)
        # For even numbers of pairs the median is the average of the middle two.
        middle = i.numel() // 2
        ordered = dyy.sort(dim=1).values
        bandwidth_sq = ordered[:, (i.numel() - 1) // 2 : middle + 1].mean(
            dim=1, keepdim=True
        )
        torch._assert_async(
            (bandwidth_sq > 0).all(), "Zero median pairwise distance in X"
        )
        factor = -0.5 / bandwidth_sq
        within = (dxx * factor).exp().mean(1) + (dyy * factor).exp().mean(1)
        between = (dxy * factor[:, :, None]).exp().mean((1, 2))
        return (within - 2 * between).mean()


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
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, gene_dim), nn.ReLU()
        )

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
    def __init__(self, encoder, checkpoint, mlp):
        super().__init__()
        self.encoder_source = checkpoint
        self.encoder = encoder.requires_grad_(False).eval()
        dim = (encoder.num_centers + 1) * encoder.latent_dim
        self.decoder = MLPDecoder(dim, encoder.gene_dim, **mlp)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x, noise):
        if noise is None or noise.shape != x.shape:
            raise ValueError("Expected starting noise matching X")
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            population = self.encoder(x.float())
        return self.decoder(population, noise)

    def losses(self, x, generator, counts=None):
        noise = torch.randn(x.shape, device=x.device, generator=generator)
        loss = gaussian_mmd2(self(x, noise), x)
        return loss, loss.new_zeros(())

    @torch.no_grad()
    def generate(self, x, noise, stream):
        return {"pop": self(x, noise)}


def build(cfg, seed, device, data):
    spec = cfg["variant"]
    checkpoint = Path(spec["encoder_checkpoint"].format(seed=seed))
    source = PopAutoencoder(cfg["preprocess"]["expected_genes"], cfg["model"])
    source.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    return FrozenPopulationMLP(source.encoder, checkpoint, spec["mlp"]).to(device)
