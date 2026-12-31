"""Independent learned sigmoid moments and depth-conditional NB population decoding."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .pop_encoder import PopulationEncoder


def log_normalize(counts):
    return torch.log1p(counts * (1e4 / counts.sum(-1, keepdim=True)))


class SigmoidMoments(PopulationEncoder):
    """Keep independent key/value networks and preserve the unnormalised centre masses."""

    def __init__(self, genes, centers=32, width=512, hidden=512):
        super().__init__(genes, centers, width, hidden, normalize_keys=True)
        del self.log_tau
        self.bias = nn.Parameter(torch.zeros(centers))

    def compute_kernel_weights(self, keys):
        cosine = F.normalize(keys.float(), dim=-1, eps=1e-6) @ self._effective_centers_fp32().T
        return torch.sigmoid(cosine * math.sqrt(self.latent_dim) + self.bias)


class ConditionalNB(nn.Module):
    """One conditional VAE. The posterior uses a cell only for the training bound."""

    def __init__(self, genes, latent=32, hidden=512):
        super().__init__()
        self.latent = latent
        self.encoder = SigmoidMoments(genes, hidden=hidden)
        self.summary = nn.Sequential(
            nn.Linear(33 * 512, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 256), nn.LayerNorm(256),
        )
        self.cell = nn.Sequential(nn.Linear(genes, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.posterior = nn.Sequential(nn.Linear(hidden+256, 256), nn.SiLU(), nn.Linear(256, latent * 2))
        self.mix = nn.Sequential(nn.Linear(256+latent, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.readout = nn.Linear(hidden, genes)
        self.log_dispersion = nn.Parameter(torch.full((genes,), 1.0))

    def encode(self, counts):
        return self.encoder(log_normalize(counts.float())).flatten(1)

    def context(self, code):
        p = code.view(-1, 33, 512)
        cov = p[:, 1:, 1:] - p[:, 1:, :1] * p[:, :1, 1:]
        # Re-express the cross block without losing any information.
        x = torch.cat([p[:, 0], p[:, 1:, 0], (10 * cov).flatten(1)], 1)
        return self.summary(x)

    def proportions(self, context, noise):
        x = self.mix(torch.cat([context[:, None].expand(-1, noise.shape[1], -1), noise], -1))
        return (self.readout(x + self.body(x))).float().softmax(-1)

    @property
    def theta(self):
        return F.softplus(self.log_dispersion.float()) + 1e-3

    def objective(self, counts, kl_weight=1.0):
        """Negative ELBO per cell. Depth is conditioned on, never reconstructed as a label."""
        x = counts.float()
        norm = log_normalize(x)
        ctx = self.context(self.encoder(norm).flatten(1))
        q = self.posterior(torch.cat([self.cell(norm), ctx[:, None].expand(-1, x.shape[1], -1)], -1))
        loc, lv = q.float().chunk(2, -1)
        lv = lv.clamp(-10, 6)
        z = loc + torch.randn_like(loc) * torch.exp(0.5 * lv)
        freq = self.proportions(ctx, z)
        t = self.theta
        mu = (freq * x.sum(-1, keepdim=True)).clamp_min(1e-12)
        log1 = torch.log1p(mu / t)
        # The data-only log(x!) is retained to report the actual negative log likelihood.
        ll = torch.lgamma(x+t)-torch.lgamma(t)-torch.lgamma(1+x) - t*log1
        ll = ll + x * (mu.log()-t.log()-log1)
        nll = -ll.sum(-1).mean()
        kl = (0.5 * (lv.exp() + loc.square() - lv - 1)).sum(-1).mean()
        return nll + kl_weight * kl, nll.detach(), kl.detach()

    @torch.no_grad()
    def decode(self, code, n, seed, depth, audit=False):
        """Return counts by Gamma-Poisson sampling, with the same random stream per input."""
        if depth.shape != (n,) or not torch.all(depth > 0):
            raise ValueError("Need one positive external exposure for each generated row")
        rng = torch.Generator(device=code.device).manual_seed(int(seed))
        z = torch.randn((1, n, self.latent), generator=rng, device=code.device)
        prop = self.proportions(self.context(code), z.expand(len(code), -1, -1))
        mu = prop * depth.to(prop)[None, :, None]
        t = self.theta
        # The auxiliary gamma draws are independent of the target given theta.
        gamma = torch._standard_gamma(t.expand(n, -1), generator=rng) / t
        state = rng.get_state()
        sampled = []
        for means in mu:
            rng.set_state(state)
            x = torch.poisson(means * gamma, generator=rng)
            blank = (x.sum(-1) == 0).nonzero().flatten()
            while len(blank):
                rates = torch._standard_gamma(t.expand(len(blank), -1), generator=rng) / t
                x[blank] = torch.poisson(means[blank] * rates, generator=rng)
                blank = blank[x[blank].sum(-1) == 0]
            sampled.append(x)
        counts = torch.stack(sampled)
        if audit:
            logp0 = -(t.double() * torch.log1p(mu.double()/t.double())).sum(-1)
            return counts, mu.double().sum(-1), logp0
        return counts
