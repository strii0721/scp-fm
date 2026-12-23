"""Population-conditioned ZINB parameters with a fixed Gaussian factor basis."""

import math

import torch
from torch import nn

from src.nn.count_utils import log_cp10k
from src.nn.normal_scores import factor_target, normal_scores, pit_noise
from src.nn.zinb_marginal import fit_zinb, marginal_nll
from src.nn.zinb_quantile import quantile


def dependence_gaussians(rotation, psi, s, factors, shared_noise, independent_noise):
    """Standardize the shared-factor draw and the independent noise separately."""
    weight = factors * s.sqrt().unsqueeze(1)
    shared = weight @ rotation.T + psi.sqrt() * shared_noise
    variance = s @ rotation.square().T + psi
    return shared / variance.sqrt().unsqueeze(1), independent_noise


class CopulaDecoder(nn.Module):
    """Predict per-column ZINB parameters and 32 log factor variances directly from P."""

    def __init__(self, gene_dim, cfg):
        super().__init__()
        self.columns = dim = gene_dim + 1
        self.spec = spec = cfg["copula"]
        self.rank = rank = spec["rank"]
        self.model_dim = dim
        width = spec["hidden_dim"]
        size = (cfg["num_centers"] + 1) * cfg["latent_dim"]
        self.hidden = nn.Sequential(
            nn.Flatten(1), nn.Linear(size, width), nn.LayerNorm(width), nn.SiLU()
        )
        self.marginals = nn.Linear(width, 3 * dim)
        self.log_variance = nn.Linear(width, rank)
        # Saved in the weights. They are fixed statistics, never optimizer parameters.
        for name, shape in (
            ("rotation", (dim, rank)),
            ("center", (dim,)),
            ("scale", (dim,)),
            ("psi", (dim,)),
            ("residual", (rank,)),
        ):
            self.register_buffer(name, torch.full(shape, torch.nan))
        self.register_buffer("uniforms", None, persistent=False)

    @torch.no_grad()
    def bind(self, basis):
        for name in ("rotation", "center", "scale", "psi", "residual"):
            buffer = getattr(self, name)
            tensor = torch.as_tensor(basis[name])
            if tensor.shape != buffer.shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid control statistic: {name}")
            if name in ("scale", "psi", "residual") and not (tensor > 0).all():
                raise ValueError(f"Expected positive control statistic: {name}")
            buffer.copy_(tensor)

    def forward(self, population):
        # Compute the small population-level network in full precision.
        with torch.autocast(population.device.type, enabled=False):
            h = self.hidden(population.float())
            p, lm, lt = self.marginals(h).chunk(3, dim=-1)
            spec = self.spec
            lo, hi = math.log(spec["min_parameter"]), math.log(spec["max_parameter"])
            eps = torch.finfo(p.dtype).eps
            pi = p.sigmoid().clamp(eps, 1 - eps)
            mu, theta = lm.clamp(lo, hi).exp(), lt.clamp(lo, hi).exp()
            log_s = self.log_variance(h).clamp_min(math.log(spec["fit_epsilon"]))
            return (pi, mu, theta), log_s

    def loss_components(self, counts, population, generator):
        spec = self.spec
        prediction, log_s = self(population)
        with torch.autocast(counts.device.type, enabled=False):
            with torch.no_grad():
                if self.uniforms is None or self.uniforms.shape != counts.shape[1:]:
                    self.uniforms = pit_noise(
                        *counts.shape[1:], spec["pit_seed"], counts.device
                    )
                target = fit_zinb(counts, spec)
                scores = normal_scores(counts, target, self.uniforms)
                variances = factor_target(
                    scores,
                    self.rotation,
                    self.center,
                    self.scale,
                    self.residual,
                    spec["fit_epsilon"],
                )
            nll = marginal_nll(prediction, target, generator, spec)
            dependence = (log_s - variances.log()).square().mean()
            return nll, spec["dependence_weight"] * dependence

    @torch.no_grad()
    def sample_pair(self, population, cells, generators):
        """Both groups use exactly the same predicted marginal distributions."""
        parameters, log_s = self(population)
        batch = population.shape[0]

        def normal(width, generator):
            return torch.randn(
                (batch, cells, width),
                device=population.device,
                dtype=torch.float64,
                generator=generator,
            )

        factor_stream, local_stream, independent_stream = generators
        draws = dependence_gaussians(
            self.rotation.double(),
            self.psi.double(),
            log_s.double().exp(),
            normal(self.rank, factor_stream),
            normal(self.columns, local_stream),
            normal(self.columns, independent_stream),
        )
        # Keep the maximum representable probability strictly below one. A
        # negative binomial distribution has no finite quantile at exactly one.
        upper = 1 - torch.finfo(torch.float64).eps / 2
        return tuple(
            log_cp10k(quantile(torch.special.ndtr(z).clamp_max_(upper), *parameters))
            for z in draws
        )
