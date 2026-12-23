"""EXP_017 cell-level negative binomial decoder with a learned log depth."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from src.nn.count_utils import log_cp10k
from src.nn.pop_cvae import _ConditionalCellBackbone, _positive


def _nb_nll(counts, log_mu, log_theta):
    theta = log_theta.exp()
    log_odds = log_mu - log_theta
    # The two softplus terms avoid constructing probabilities close to zero or one.
    return (
        torch.lgamma(counts + 1)
        + (torch.lgamma(theta) - torch.lgamma(theta + counts))
        + theta * F.softplus(log_odds)
        + counts * F.softplus(-log_odds)
    )


def count_nll(
    counts: torch.Tensor,
    logits: torch.Tensor,
    log_theta: torch.Tensor,
    location: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Joint NLL per column. The observed depth sets the NB means during training."""
    counts = counts.float()
    log_depth = counts.sum(dim=-1).log()
    log_mu = log_depth.unsqueeze(-1) + F.log_softmax(logits, dim=-1)
    # Aggregated counts can exceed 100,000. Evaluate that column in double
    # precision to keep cancellation between the log-gamma terms accurate.
    sizes = (counts.shape[-1] - 1, 1)
    genes, other = counts.split(sizes, dim=-1)
    gene_mu, other_mu = log_mu.split(sizes, dim=-1)
    gene_theta, other_theta = log_theta.split(sizes, dim=-1)
    nb = _nb_nll(genes, gene_mu, gene_theta).sum(dim=-1)
    aggregate = _nb_nll(other.double(), other_mu.double(), other_theta.double())
    depth = (
        0.5 * ((log_depth - location) / scale).square()
        + scale.log()
        + 0.5 * math.log(2 * math.pi)
    )
    return (nb + aggregate.squeeze(-1).float() + depth).mean() / counts.shape[-1]


class CountCellVAE(_ConditionalCellBackbone):
    """The count vector includes one final column for all non-shared genes."""

    def __init__(self, gene_dim: int, model_cfg: dict):
        super().__init__(gene_dim, model_cfg)
        self.columns = gene_dim + 1
        self.share_head = nn.Linear(self.model_dim, self.columns)
        self.dispersion_head = nn.Linear(self.model_dim, self.columns)
        self.depth_head = nn.Linear(self.model_dim, 2)
        # Initialize log L at one count per column with unit log standard deviation.
        nn.init.zeros_(self.depth_head.weight)
        with torch.no_grad():
            self.depth_head.bias[0] = math.log(self.columns)
            self.depth_head.bias[1] = math.log(math.expm1(1))

    def decode(self, z: torch.Tensor, pop_emb: torch.Tensor):
        """Return share logits, log dispersions and the mean and SD of log L."""
        h = self._decode_hidden(z, pop_emb)
        logits = self.share_head(h).float()
        log_theta = self.dispersion_head(h).float()
        with torch.autocast(h.device.type, enabled=False):
            # Small changes in predicted log depth can be lost to bfloat16 rounding.
            location, raw_scale = self.depth_head(h.float()).unbind(dim=-1)
        return logits, log_theta, location, _positive(raw_scale)

    def loss_components(
        self,
        x: torch.Tensor,
        pop_emb: torch.Tensor,
        generator: torch.Generator,
        *,
        counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use normalized expression in the posterior and raw counts in the NLL."""
        if counts.shape != (*x.shape[:-1], self.columns):
            raise ValueError("Expected aligned counts including the non-shared column")
        mu, sigma = self.posterior(x, pop_emb)
        eps = torch.randn(
            mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
        )
        params = self.decode(mu + sigma * eps, pop_emb)
        with torch.autocast(x.device.type, enabled=False):
            nll = count_nll(counts, *params)
            kl = 0.5 * (mu.square() + sigma.square() - 1 - 2 * sigma.log())
            return nll, kl.sum(dim=-1).mean() / self.columns

    @torch.no_grad()
    def sample_pair(
        self,
        pop_emb: torch.Tensor,
        noise: torch.Tensor,
        *,
        depth_rng: torch.Generator,
        count_rng: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate normalized count samples and means using one shared parameter draw."""
        if (
            noise.ndim != 3
            or noise.shape[0] != pop_emb.shape[0]
            or noise.shape[-1] != self.model_dim
        ):
            raise ValueError("Expected one prior vector per generated cell")
        if depth_rng is count_rng:
            raise ValueError("Use independent streams for depth and count sampling")
        logits, log_theta, location, scale = self.decode(noise, pop_emb)
        eps = torch.randn(
            location.shape,
            device=location.device,
            dtype=torch.float64,
            generator=depth_rng,
        )
        depth = (location.double() + scale.double() * eps).exp()
        # The unrounded comparison and the draws share depth and gene fractions.
        mean = depth.unsqueeze(-1) * logits.double().softmax(dim=-1)
        theta = log_theta.double().exp()
        if not (
            (mean.isfinite() & theta.isfinite() & (theta > 0)).all()
            and (depth > 0).all()
        ):
            raise FloatingPointError("Invalid negative binomial parameters")

        # The public NegativeBinomial.sample() does not take a generator.
        # With rate ~ Gamma(shape=theta, scale=mu/theta), Poisson(rate)
        # has mean mu and variance mu + mu**2/theta.
        rate = torch._standard_gamma(theta, generator=count_rng)
        rate.mul_(mean).div_(theta)
        sampled = torch.poisson(rate, generator=count_rng)
        return log_cp10k(sampled), log_cp10k(mean)
